"""
train.py
========
Full training pipeline for SOLARIS and baseline models.

Features
────────
  • Train / validation loops with physics-informed loss
  • Early stopping on validation MSE
  • CosineAnnealingLR scheduler
  • Automatic GPU / MPS / CPU device selection
  • Checkpoint saving (best model by val loss)
  • Per-epoch logging with loss component breakdown
"""

import os
import time
import argparse
import json
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data_pipeline import build_dataset
from dataset import make_loaders
from model_transformer import (
    SOLARISTransformer,
    LSTMForecaster,
    LinearForecaster,
    VanillaTransformer,
    count_parameters,
)
from physics_loss import PhysicsLoss, extract_physics_features


# ── Device selection ──────────────────────────────────────────────────────────
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Early Stopping ────────────────────────────────────────────────────────────
class EarlyStopping:
    """
    Stops training when validation loss stops improving.

    Parameters
    ----------
    patience  : Number of epochs to wait before stopping
    min_delta : Minimum improvement to reset the counter
    """

    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_loss  = float("inf")
        self.best_state = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.best_state = deepcopy(model.state_dict())
            self.counter    = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# ── One training epoch ────────────────────────────────────────────────────────
def train_epoch(
    model:           nn.Module,
    loader:          torch.utils.data.DataLoader,
    optimizer:       torch.optim.Optimizer,
    loss_fn:         PhysicsLoss | nn.MSELoss,
    device:          torch.device,
    cos_zenith_idx:  int,
    clear_sky_idx:   int,
    use_physics:     bool = True,
) -> dict[str, float]:
    model.train()
    totals = {"total": 0.0, "mse": 0.0, "night": 0.0, "envelope": 0.0}
    n_batches = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)        # (B, T, F)
        y_batch = y_batch.to(device)        # (B, 1)

        optimizer.zero_grad()
        preds = model(x_batch)              # (B, 1)

        if use_physics and isinstance(loss_fn, PhysicsLoss):
            cos_z, cs_ghi = extract_physics_features(
                x_batch, cos_zenith_idx, clear_sky_idx
            )
            loss_dict = loss_fn(preds, y_batch, cos_z, cs_ghi)
            loss = loss_dict["total"]
        else:
            loss = nn.functional.mse_loss(preds, y_batch)
            loss_dict = {"total": loss, "mse": loss.detach(),
                         "night": torch.tensor(0.0), "envelope": torch.tensor(0.0)}

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for k in totals:
            totals[k] += loss_dict[k].item()
        n_batches += 1

    return {k: v / n_batches for k, v in totals.items()}


# ── Validation epoch ──────────────────────────────────────────────────────────
@torch.no_grad()
def val_epoch(
    model:           nn.Module,
    loader:          torch.utils.data.DataLoader,
    loss_fn:         PhysicsLoss | nn.MSELoss,
    device:          torch.device,
    cos_zenith_idx:  int,
    clear_sky_idx:   int,
    use_physics:     bool = True,
) -> dict[str, float]:
    model.eval()
    totals = {"total": 0.0, "mse": 0.0, "night": 0.0, "envelope": 0.0}
    n_batches = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        preds = model(x_batch)

        if use_physics and isinstance(loss_fn, PhysicsLoss):
            cos_z, cs_ghi = extract_physics_features(
                x_batch, cos_zenith_idx, clear_sky_idx
            )
            loss_dict = loss_fn(preds, y_batch, cos_z, cs_ghi)
        else:
            loss = nn.functional.mse_loss(preds, y_batch)
            loss_dict = {"total": loss, "mse": loss.detach(),
                         "night": torch.tensor(0.0), "envelope": torch.tensor(0.0)}

        for k in totals:
            totals[k] += loss_dict[k].item()
        n_batches += 1

    return {k: v / n_batches for k, v in totals.items()}


# ── Full training loop ────────────────────────────────────────────────────────
def train_model(
    model:           nn.Module,
    train_loader:    torch.utils.data.DataLoader,
    val_loader:      torch.utils.data.DataLoader,
    cfg:             dict,
    device:          torch.device,
    use_physics:     bool = True,
    checkpoint_path: str  = "best_model.pt",
) -> dict:
    """
    Train a model and return the history dict.

    cfg keys
    --------
    epochs, lr, weight_decay, patience, min_delta,
    lambda_night, lambda_envelope,
    cos_zenith_idx, clear_sky_idx
    """
    model.to(device)
    print(f"\n[train] Model: {type(model).__name__}  |  "
          f"Params: {count_parameters(model):,}  |  Device: {device}")

    optimizer = AdamW(
        model.parameters(),
        lr           = cfg.get("lr", 1e-3),
        weight_decay = cfg.get("weight_decay", 1e-4),
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=cfg.get("epochs", 100), eta_min=1e-6
    )

    if use_physics:
        loss_fn = PhysicsLoss(
            lambda_night    = cfg.get("lambda_night",    0.5),
            lambda_envelope = cfg.get("lambda_envelope", 0.3),
        )
    else:
        loss_fn = nn.MSELoss()

    early_stop = EarlyStopping(
        patience  = cfg.get("patience",  15),
        min_delta = cfg.get("min_delta", 1e-4),
    )

    history = {
        "train_total": [], "train_mse": [], "train_night": [], "train_envelope": [],
        "val_total":   [], "val_mse":   [], "val_night":   [], "val_envelope":   [],
        "lr": [],
    }

    cos_z_idx = cfg.get("cos_zenith_idx", 10)
    cs_idx    = cfg.get("clear_sky_idx",  11)

    t0 = time.time()
    for epoch in range(1, cfg.get("epochs", 100) + 1):
        tr = train_epoch(model, train_loader, optimizer, loss_fn, device,
                         cos_z_idx, cs_idx, use_physics)
        va = val_epoch(model, val_loader, loss_fn, device,
                       cos_z_idx, cs_idx, use_physics)
        scheduler.step()

        for k in ["total", "mse", "night", "envelope"]:
            history[f"train_{k}"].append(tr[k])
            history[f"val_{k}"].append(va[k])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:3d}  "
            f"train_loss={tr['total']:.4f}  val_loss={va['total']:.4f}  "
            f"(mse={va['mse']:.4f} night={va['night']:.4f} env={va['envelope']:.4f})  "
            f"lr={history['lr'][-1]:.2e}  t={elapsed:.0f}s"
        )

        if early_stop(va["total"], model):
            print(f"  [train] Early stopping at epoch {epoch}")
            break

    early_stop.restore_best(model)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"  [train] Best model saved → {checkpoint_path}  "
          f"(val_loss={early_stop.best_loss:.4f})")

    return history


# ── Train all models ──────────────────────────────────────────────────────────
def train_all(cfg: dict, output_dir: str = "outputs") -> dict:
    """
    Download data, build loaders, train SOLARIS + 3 baselines,
    save checkpoints and history.

    Returns
    -------
    histories : {model_name: history_dict}
    """
    os.makedirs(output_dir, exist_ok=True)
    device = get_device()
    print(f"[train] Using device: {device}")

    # ── Data ──
    df, feature_cols, target_col, feat_scaler, target_scaler = build_dataset(
        lat        = cfg.get("lat",        28.6),
        lon        = cfg.get("lon",        77.2),
        start_year = cfg.get("start_year", 2018),
        end_year   = cfg.get("end_year",   2023),
        cache_path = cfg.get("cache_path", "nasa_power_raw.json"),
        scaler_dir = os.path.join(output_dir, "scalers"),
    )

    train_loader, val_loader, test_loader = make_loaders(
        df,
        feature_cols,
        target_col,
        input_window = cfg.get("input_window", 48),
        horizon      = cfg.get("horizon",      1),
        batch_size   = cfg.get("batch_size",   64),
    )

    # ── Feature indices for physics loss ──
    cos_z_idx = feature_cols.index("cos_zenith")
    cs_idx    = feature_cols.index("clear_sky_ghi")
    cfg["cos_zenith_idx"] = cos_z_idx
    cfg["clear_sky_idx"]  = cs_idx

    n_features = len(feature_cols)

    # ── Model definitions ──
    models = {
        "SOLARIS": (
            SOLARISTransformer(
                n_features   = n_features,
                d_model      = cfg.get("d_model",  128),
                n_heads      = cfg.get("n_heads",  8),
                n_layers     = cfg.get("n_layers", 4),
                d_ff         = cfg.get("d_ff",     256),
                dropout      = cfg.get("dropout",  0.1),
                input_window = cfg.get("input_window", 48),
                n_outputs    = 1,
                physics_idxs = [cos_z_idx, cs_idx],
            ),
            True,   # use_physics=True
        ),
        "VanillaTransformer": (
            VanillaTransformer(
                n_features   = n_features,
                d_model      = cfg.get("d_model",  128),
                n_heads      = cfg.get("n_heads",  8),
                n_layers     = cfg.get("n_layers", 4),
                d_ff         = cfg.get("d_ff",     256),
                dropout      = cfg.get("dropout",  0.1),
                input_window = cfg.get("input_window", 48),
                n_outputs    = 1,
            ),
            False,
        ),
        "LSTM": (
            LSTMForecaster(
                n_features  = n_features,
                hidden_size = cfg.get("d_model", 128),
                n_layers    = 2,
                dropout     = cfg.get("dropout", 0.1),
                n_outputs   = 1,
            ),
            False,
        ),
        "Linear": (
            LinearForecaster(
                n_features   = n_features,
                input_window = cfg.get("input_window", 48),
                n_outputs    = 1,
            ),
            False,
        ),
    }

    histories = {}
    for name, (model, use_phys) in models.items():
        print(f"\n{'='*60}")
        print(f"  Training: {name}")
        print(f"{'='*60}")
        ckpt = os.path.join(output_dir, f"{name}_best.pt")
        hist = train_model(
            model, train_loader, val_loader,
            cfg, device,
            use_physics     = use_phys,
            checkpoint_path = ckpt,
        )
        histories[name] = hist
        # Save history to JSON
        with open(os.path.join(output_dir, f"{name}_history.json"), "w") as f:
            json.dump(hist, f, indent=2)

    # Save loaders metadata for evaluate.py
    meta = {
        "feature_cols":  feature_cols,
        "target_col":    target_col,
        "n_features":    n_features,
        "input_window":  cfg.get("input_window", 48),
        "horizon":       cfg.get("horizon", 1),
        "cos_zenith_idx": cos_z_idx,
        "clear_sky_idx":  cs_idx,
    }
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n[train] All models trained successfully.")
    return histories, test_loader, df, feature_cols, target_col, target_scaler


# ── Default config ────────────────────────────────────────────────────────────
DEFAULT_CFG = {
    # Location
    "lat": 28.6, "lon": 77.2,
    # Date range
    "start_year": 2018, "end_year": 2023,
    # Dataset
    "input_window": 48, "horizon": 1, "batch_size": 64,
    # Model
    "d_model": 128, "n_heads": 8, "n_layers": 4, "d_ff": 256, "dropout": 0.1,
    # Training
    "epochs": 100, "lr": 1e-3, "weight_decay": 1e-4,
    "patience": 15, "min_delta": 1e-4,
    # Physics loss
    "lambda_night": 0.5, "lambda_envelope": 0.3,
}


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SOLARIS models")
    parser.add_argument("--epochs",   type=int,   default=DEFAULT_CFG["epochs"])
    parser.add_argument("--lr",       type=float, default=DEFAULT_CFG["lr"])
    parser.add_argument("--horizon",  type=int,   default=1,
                        choices=[1, 6, 24], help="Forecast horizon (hours)")
    parser.add_argument("--output",   type=str,   default="outputs")
    args = parser.parse_args()

    cfg = {**DEFAULT_CFG, "epochs": args.epochs, "lr": args.lr,
           "horizon": args.horizon, "cache_path": "nasa_power_raw.json"}

    train_all(cfg, output_dir=args.output)

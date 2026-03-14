"""
evaluate.py
===========
Loads trained model checkpoints and evaluates on the held-out test set.

Metrics computed
────────────────
  RMSE   — Root Mean Squared Error
  MAE    — Mean Absolute Error
  MAPE   — Mean Absolute Percentage Error  (excludes near-zero targets)
  R²     — Coefficient of determination
  Skill  — Improvement over persistence baseline (%)

Output
──────
  • Prints a comparison table for all models
  • Returns a dict of predictions for use by visualization.py
"""

import os
import json
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import joblib

from data_pipeline import build_dataset
from dataset import make_loaders
from model_transformer import (
    SOLARISTransformer,
    LSTMForecaster,
    LinearForecaster,
    VanillaTransformer,
)


# ── Metric functions ───────────────────────────────────────────────────────────
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    """
    MAPE excluding samples where |y_true| < eps (near-zero irradiance
    at night would blow up percentage error).
    eps is in the original (non-normalised) unit space — apply after inverting.
    """
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-8))


def skill_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline_rmse: float,
) -> float:
    """Skill score vs persistence: 1 - RMSE_model / RMSE_baseline (%)."""
    model_rmse = rmse(y_true, y_pred)
    return float((1 - model_rmse / baseline_rmse) * 100)


def persistence_forecast(y_true: np.ndarray) -> np.ndarray:
    """
    Naive persistence: ŷ(t) = y(t-1).
    Shift true values by 1 step.
    """
    return np.concatenate([[y_true[0]], y_true[:-1]])


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def get_predictions(
    model:   nn.Module,
    loader:  DataLoader,
    device:  torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run model on loader and collect all predictions and targets.

    Returns
    -------
    y_pred : (N,)  normalised predictions
    y_true : (N,)  normalised targets
    """
    model.eval()
    model.to(device)
    preds_list, true_list = [], []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        out = model(x_batch)
        preds_list.append(out.cpu().numpy())
        true_list.append(y_batch.numpy())

    y_pred = np.concatenate(preds_list).ravel()
    y_true = np.concatenate(true_list).ravel()
    return y_pred, y_true


# ── Build models (mirrors train.py) ───────────────────────────────────────────
def build_models(meta: dict) -> dict:
    n    = meta["n_features"]
    w    = meta["input_window"]
    cz   = meta["cos_zenith_idx"]
    cs   = meta["clear_sky_idx"]

    return {
        "SOLARIS": SOLARISTransformer(
            n_features=n, d_model=128, n_heads=8, n_layers=4, d_ff=256,
            dropout=0.1, input_window=w, n_outputs=1,
            physics_idxs=[cz, cs],
        ),
        "VanillaTransformer": VanillaTransformer(
            n_features=n, d_model=128, n_heads=8, n_layers=4, d_ff=256,
            dropout=0.1, input_window=w, n_outputs=1,
        ),
        "LSTM": LSTMForecaster(
            n_features=n, hidden_size=128, n_layers=2, dropout=0.1, n_outputs=1,
        ),
        "Linear": LinearForecaster(n_features=n, input_window=w, n_outputs=1),
    }


# ── Main evaluation ────────────────────────────────────────────────────────────
def evaluate_all(
    output_dir: str = "outputs",
    lat: float      = 28.6,
    lon: float      = 77.2,
    start_year: int = 2018,
    end_year:   int = 2023,
) -> dict:
    """
    Load all saved checkpoints, run inference on the test set, and print
    a formatted metrics table.

    Returns
    -------
    results : {
        'metrics': {model_name: {RMSE, MAE, MAPE, R2, Skill}},
        'predictions': {model_name: {'pred': np.ndarray, 'true': np.ndarray}},
    }
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load metadata saved by train.py
    meta_path = os.path.join(output_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"meta.json not found in {output_dir}. Run train.py first."
        )
    with open(meta_path) as f:
        meta = json.load(f)

    # Load target scaler to invert normalisation
    scaler_path = os.path.join(output_dir, "scalers", "target_scaler.pkl")
    target_scaler = joblib.load(scaler_path)

    # Rebuild dataset and test loader
    df, feature_cols, target_col, _, _ = build_dataset(
        lat=lat, lon=lon,
        start_year=start_year, end_year=end_year,
        cache_path="nasa_power_raw.json",
        scaler_dir=os.path.join(output_dir, "scalers"),
    )
    _, _, test_loader = make_loaders(
        df, feature_cols, target_col,
        input_window = meta["input_window"],
        horizon      = meta["horizon"],
        batch_size   = 512,
    )

    # Build model architectures
    models = build_models(meta)

    results = {"metrics": {}, "predictions": {}}
    persist_rmse = None

    for name, model in models.items():
        ckpt = os.path.join(output_dir, f"{name}_best.pt")
        if not os.path.exists(ckpt):
            print(f"[evaluate] Checkpoint not found: {ckpt} — skipping {name}")
            continue

        model.load_state_dict(torch.load(ckpt, map_location=device))
        y_pred_norm, y_true_norm = get_predictions(model, test_loader, device)

        # Invert normalisation → original W/m² space
        y_pred = target_scaler.inverse_transform(
            y_pred_norm.reshape(-1, 1)
        ).ravel()
        y_true = target_scaler.inverse_transform(
            y_true_norm.reshape(-1, 1)
        ).ravel()

        # Clip physically impossible negatives
        y_pred = np.clip(y_pred, 0.0, None)

        # Compute metrics
        if persist_rmse is None:
            pers = persistence_forecast(y_true)
            persist_rmse = rmse(y_true, pers)

        metrics = {
            "RMSE":  rmse(y_true, y_pred),
            "MAE":   mae(y_true, y_pred),
            "MAPE":  mape(y_true, y_pred, eps=10.0),
            "R2":    r2(y_true, y_pred),
            "Skill": skill_score(y_true, y_pred, persist_rmse),
        }
        results["metrics"][name]       = metrics
        results["predictions"][name]   = {"pred": y_pred, "true": y_true}

    # ── Print table ──
    print("\n" + "="*74)
    print(f"  {'Model':<22}  {'RMSE':>8}  {'MAE':>8}  {'MAPE%':>8}  "
          f"{'R²':>6}  {'Skill%':>8}")
    print("-"*74)
    for name, m in results["metrics"].items():
        print(
            f"  {name:<22}  {m['RMSE']:>8.2f}  {m['MAE']:>8.2f}  "
            f"{m['MAPE']:>8.2f}  {m['R2']:>6.3f}  {m['Skill']:>8.2f}"
        )
    print(f"  {'Persistence (baseline)':<22}  {persist_rmse:>8.2f}  "
          f"{'—':>8}  {'—':>8}  {'—':>6}  {'0.00':>8}")
    print("="*74)
    print("  Units: RMSE / MAE in W/m²  |  MAPE in %  |  Skill vs persistence\n")

    # Save metrics to JSON
    safe_metrics = {
        k: {mk: (float(mv) if np.isfinite(mv) else None)
            for mk, mv in v.items()}
        for k, v in results["metrics"].items()
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(safe_metrics, f, indent=2)

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="outputs")
    args = parser.parse_args()
    evaluate_all(output_dir=args.output)

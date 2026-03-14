"""
main.py
=======
Single entry point for the SOLARIS project.

Usage
─────
  # Full pipeline: download → train → evaluate → visualise
  python main.py

  # Skip training, just evaluate + visualise (requires existing checkpoints)
  python main.py --skip-train

  # Train for a specific horizon
  python main.py --horizon 6

  # Quick smoke-test with synthetic data (no internet needed)
  python main.py --smoke-test
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import torch

# ── Argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="SOLARIS Solar Irradiance Forecasting")
parser.add_argument("--horizon",     type=int,   default=1, choices=[1, 6, 24])
parser.add_argument("--epochs",      type=int,   default=100)
parser.add_argument("--lr",          type=float, default=1e-3)
parser.add_argument("--batch-size",  type=int,   default=64)
parser.add_argument("--output",      type=str,   default="outputs")
parser.add_argument("--skip-train",  action="store_true")
parser.add_argument("--smoke-test",  action="store_true",
                    help="Run with synthetic data (no NASA API needed)")
args = parser.parse_args()


# ── Smoke-test: generate synthetic dataset ────────────────────────────────────
def make_synthetic_dataset(n_hours: int = 5000) -> pd.DataFrame:
    """
    Create a plausible-looking synthetic solar irradiance DataFrame.
    Used for unit-testing the pipeline without internet access.
    """
    rng   = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=n_hours, freq="1h", tz="UTC")
    doy   = dates.dayofyear
    hour  = dates.hour

    # Synthetic clear-sky GHI
    lat_r  = np.deg2rad(28.6)
    decl   = np.deg2rad(23.45 * np.sin(np.deg2rad(360 / 365 * (doy - 81))))
    ha_r   = np.deg2rad((hour - 12) * 15)
    cos_z  = np.clip(
        np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha_r),
        0, 1
    )
    cs_ghi = 1361.0 * cos_z

    # Add cloud/atmospheric attenuation
    cloud     = rng.beta(2, 5, n_hours)
    irradiance = cs_ghi * (1 - 0.75 * cloud) + rng.normal(0, 10, n_hours)
    irradiance = np.clip(irradiance, 0, None)

    df = pd.DataFrame({
        "irradiance":  irradiance.astype(np.float32),
        "temperature": (25 + 10 * cos_z + rng.normal(0, 2, n_hours)).astype(np.float32),
        "humidity":    np.clip(60 - 20 * cos_z + rng.normal(0, 5, n_hours), 10, 100).astype(np.float32),
        "wind_speed":  np.abs(rng.normal(3, 1.5, n_hours)).astype(np.float32),
        "cloud_cover": (cloud * 100).astype(np.float32),
    }, index=dates)

    # Add time features
    df["hour_sin"]  = np.sin(2 * np.pi * hour  / 24).astype(np.float32)
    df["hour_cos"]  = np.cos(2 * np.pi * hour  / 24).astype(np.float32)
    df["doy_sin"]   = np.sin(2 * np.pi * doy   / 365.25).astype(np.float32)
    df["doy_cos"]   = np.cos(2 * np.pi * doy   / 365.25).astype(np.float32)
    df["month_sin"] = np.sin(2 * np.pi * dates.month / 12).astype(np.float32)
    df["month_cos"] = np.cos(2 * np.pi * dates.month / 12).astype(np.float32)
    df["cos_zenith"]   = cos_z.astype(np.float32)
    df["clear_sky_ghi"] = cs_ghi.astype(np.float32)

    return df


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(args.output, exist_ok=True)

    cfg = {
        "lat": 28.6, "lon": 77.2,
        "start_year": 2018, "end_year": 2023,
        "input_window": 48, "horizon": args.horizon,
        "batch_size": args.batch_size,
        "d_model": 128, "n_heads": 8, "n_layers": 4, "d_ff": 256,
        "dropout": 0.1,
        "epochs": args.epochs, "lr": args.lr,
        "weight_decay": 1e-4, "patience": 15, "min_delta": 1e-4,
        "lambda_night": 0.5, "lambda_envelope": 0.3,
        "cache_path": "nasa_power_raw.json",
    }

    print("=" * 60)
    print("  SOLARIS — Solar Irradiance Forecasting")
    print("  Physics-Informed Temporal Transformers")
    print("=" * 60)
    print(f"  Horizon      : {args.horizon}h ahead")
    print(f"  Epochs       : {args.epochs}")
    print(f"  Output dir   : {args.output}")
    print(f"  Smoke test   : {args.smoke_test}")
    print("=" * 60)

    # ── Data ──────────────────────────────────────────────────────────────────
    if args.smoke_test:
        print("\n[main] Smoke-test mode: using synthetic data")
        from sklearn.preprocessing import StandardScaler
        import joblib

        df = make_synthetic_dataset(n_hours=8760)

        feature_cols = [
            "temperature", "humidity", "wind_speed", "cloud_cover",
            "hour_sin", "hour_cos", "doy_sin", "doy_cos",
            "month_sin", "month_cos", "cos_zenith", "clear_sky_ghi",
        ]
        target_col = "irradiance"

        os.makedirs(os.path.join(args.output, "scalers"), exist_ok=True)
        feat_scaler   = StandardScaler().fit(df[feature_cols])
        target_scaler = StandardScaler().fit(df[[target_col]])
        df[feature_cols]    = feat_scaler.transform(df[feature_cols])
        df[[target_col]]    = target_scaler.transform(df[[target_col]])
        joblib.dump(feat_scaler,   os.path.join(args.output, "scalers", "feat_scaler.pkl"))
        joblib.dump(target_scaler, os.path.join(args.output, "scalers", "target_scaler.pkl"))

    else:
        from data_pipeline import build_dataset
        df, feature_cols, target_col, feat_scaler, target_scaler = build_dataset(
            lat=cfg["lat"], lon=cfg["lon"],
            start_year=cfg["start_year"], end_year=cfg["end_year"],
            cache_path=cfg["cache_path"],
            scaler_dir=os.path.join(args.output, "scalers"),
        )

    from dataset import make_loaders
    train_loader, val_loader, test_loader = make_loaders(
        df, feature_cols, target_col,
        input_window = cfg["input_window"],
        horizon      = cfg["horizon"],
        batch_size   = cfg["batch_size"],
    )

    cos_z_idx  = feature_cols.index("cos_zenith")
    cs_idx     = feature_cols.index("clear_sky_ghi")
    cfg["cos_zenith_idx"] = cos_z_idx
    cfg["clear_sky_idx"]  = cs_idx
    n_features = len(feature_cols)

    # Save meta for evaluate.py
    meta = {
        "feature_cols": feature_cols, "target_col": target_col,
        "n_features": n_features, "input_window": cfg["input_window"],
        "horizon": cfg["horizon"], "cos_zenith_idx": cos_z_idx,
        "clear_sky_idx": cs_idx,
    }
    with open(os.path.join(args.output, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ── Training ───────────────────────────────────────────────────────────────
    if not args.skip_train:
        from train import train_model, get_device
        from model_transformer import (
            SOLARISTransformer, VanillaTransformer,
            LSTMForecaster, LinearForecaster,
        )

        device = get_device()
        models = {
            "SOLARIS": (
                SOLARISTransformer(
                    n_features=n_features, d_model=cfg["d_model"],
                    n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
                    d_ff=cfg["d_ff"], dropout=cfg["dropout"],
                    input_window=cfg["input_window"], n_outputs=1,
                    physics_idxs=[cos_z_idx, cs_idx],
                ),
                True,
            ),
            "VanillaTransformer": (
                VanillaTransformer(
                    n_features=n_features, d_model=cfg["d_model"],
                    n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
                    d_ff=cfg["d_ff"], dropout=cfg["dropout"],
                    input_window=cfg["input_window"], n_outputs=1,
                ),
                False,
            ),
            "LSTM": (
                LSTMForecaster(
                    n_features=n_features, hidden_size=cfg["d_model"],
                    n_layers=2, dropout=cfg["dropout"], n_outputs=1,
                ),
                False,
            ),
            "Linear": (
                LinearForecaster(
                    n_features=n_features,
                    input_window=cfg["input_window"], n_outputs=1,
                ),
                False,
            ),
        }

        for name, (model, use_phys) in models.items():
            print(f"\n{'─'*50}")
            ckpt = os.path.join(args.output, f"{name}_best.pt")
            train_model(
                model, train_loader, val_loader, cfg, device,
                use_physics=use_phys, checkpoint_path=ckpt,
            )

    # ── Evaluation ─────────────────────────────────────────────────────────────
    print("\n[main] Evaluating all models …")
    from evaluate import evaluate_all
    results = evaluate_all(
        output_dir = args.output,
        lat        = cfg["lat"],
        lon        = cfg["lon"],
        start_year = cfg["start_year"],
        end_year   = cfg["end_year"],
    )

    # ── Visualisation ──────────────────────────────────────────────────────────
    print("\n[main] Generating plots …")
    from visualization import generate_all_plots
    generate_all_plots(
        predictions = results["predictions"],
        metrics     = results["metrics"],
        output_dir  = args.output,
    )

    print(f"\n[main] Done. All outputs saved to: {args.output}/")
    print("  Files:")
    for f in sorted(os.listdir(args.output)):
        print(f"    {f}")


if __name__ == "__main__":
    main()

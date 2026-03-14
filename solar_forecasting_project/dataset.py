"""
dataset.py
==========
PyTorch Dataset and DataLoader factory for sliding-window time-series
forecasting.

Window layout
─────────────
  │←── input_window (e.g. 48 h) ──→│←── horizon ──→│
  t-47  …  t-1   t                  t+1  …  t+horizon

The model receives [input_window, n_features] and must predict the
irradiance value(s) at [t+1 … t+horizon].
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class SolarDataset(Dataset):
    """
    Sliding-window dataset for solar irradiance forecasting.

    Parameters
    ----------
    df            : normalised DataFrame (rows = hourly timesteps)
    feature_cols  : list of input feature column names
    target_col    : name of the irradiance target column
    input_window  : number of historical hours fed to the model
    horizon       : forecast horizon in hours (1, 6, or 24)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        input_window: int = 48,
        horizon: int = 1,
    ):
        self.input_window = input_window
        self.horizon      = horizon

        # Convert to numpy for fast indexing
        self.X = df[feature_cols].values.astype(np.float32)   # (T, F)
        self.y = df[target_col].values.astype(np.float32)     # (T,)

        # Total usable samples
        self.n_samples = len(df) - input_window - horizon + 1

        if self.n_samples <= 0:
            raise ValueError(
                f"Not enough data: {len(df)} rows, "
                f"input_window={input_window}, horizon={horizon}"
            )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        """
        Returns
        -------
        x_seq  : Tensor (input_window, n_features)   — historical features
        y_val  : Tensor (1,)                          — target at t+horizon
        """
        start = idx
        end   = idx + self.input_window

        x_seq = torch.tensor(self.X[start:end])           # (W, F)
        y_val = torch.tensor([self.y[end + self.horizon - 1]])  # (1,)

        return x_seq, y_val


class MultiHorizonSolarDataset(Dataset):
    """
    Variant that returns targets for all three horizons simultaneously.
    Useful when training a single model for 1h / 6h / 24h forecasting.

    Returns
    -------
    x_seq  : (input_window, n_features)
    y_multi: (3,)  — [irr at t+1, irr at t+6, irr at t+24]
    """

    HORIZONS = [1, 6, 24]

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        input_window: int = 48,
    ):
        self.input_window = input_window
        max_horizon       = max(self.HORIZONS)

        self.X = df[feature_cols].values.astype(np.float32)
        self.y = df[target_col].values.astype(np.float32)

        self.n_samples = len(df) - input_window - max_horizon + 1
        if self.n_samples <= 0:
            raise ValueError("Not enough data for MultiHorizonSolarDataset.")

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        start = idx
        end   = idx + self.input_window

        x_seq  = torch.tensor(self.X[start:end])
        y_vals = torch.tensor([
            self.y[end + h - 1] for h in self.HORIZONS
        ])                                                   # (3,)

        return x_seq, y_vals


# ── Train / Val / Test split ───────────────────────────────────────────────────
def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac:   float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chronological split — never shuffle time series!

    Default: 70 % train | 15 % val | 15 % test
    """
    n     = len(df)
    t1    = int(n * train_frac)
    t2    = int(n * (train_frac + val_frac))

    train = df.iloc[:t1]
    val   = df.iloc[t1:t2]
    test  = df.iloc[t2:]

    print(f"[dataset] Split  →  train: {len(train):,}  "
          f"val: {len(val):,}  test: {len(test):,}  rows")
    return train, val, test


# ── DataLoader factory ─────────────────────────────────────────────────────────
def make_loaders(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str     = "irradiance",
    input_window: int   = 48,
    horizon: int        = 1,
    batch_size: int     = 64,
    num_workers: int    = 0,
    multi_horizon: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders from a single normalised DataFrame.

    Parameters
    ----------
    multi_horizon : If True, use MultiHorizonSolarDataset (targets for
                    1h, 6h, 24h simultaneously).

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    train_df, val_df, test_df = temporal_split(df)

    DatasetClass = MultiHorizonSolarDataset if multi_horizon else SolarDataset

    def _make(split_df, shuffle):
        if multi_horizon:
            ds = DatasetClass(split_df, feature_cols, target_col, input_window)
        else:
            ds = DatasetClass(split_df, feature_cols, target_col,
                              input_window, horizon)
        return DataLoader(
            ds,
            batch_size  = batch_size,
            shuffle     = shuffle,
            num_workers = num_workers,
            pin_memory  = torch.cuda.is_available(),
        )

    train_loader = _make(train_df, shuffle=True)
    val_loader   = _make(val_df,   shuffle=False)
    test_loader  = _make(test_df,  shuffle=False)

    print(f"[dataset] Loaders  →  train: {len(train_loader.dataset):,}  "
          f"val: {len(val_loader.dataset):,}  "
          f"test: {len(test_loader.dataset):,}  samples")
    return train_loader, val_loader, test_loader


# ── Quick sanity check ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Synthetic data to validate shapes without downloading
    T      = 2000
    F      = 12
    dates  = pd.date_range("2020-01-01", periods=T, freq="1h", tz="UTC")
    rng    = np.random.default_rng(42)
    data   = rng.standard_normal((T, F + 1))
    cols   = [f"feat_{i}" for i in range(F)] + ["irradiance"]
    df     = pd.DataFrame(data, index=dates, columns=cols)

    feats  = [f"feat_{i}" for i in range(F)]

    # Single-horizon
    ds = SolarDataset(df, feats, "irradiance", input_window=48, horizon=6)
    x, y = ds[0]
    print(f"SolarDataset       x: {x.shape}  y: {y.shape}")  # (48,12) (1,)

    # Multi-horizon
    ds2 = MultiHorizonSolarDataset(df, feats, "irradiance", input_window=48)
    x2, y2 = ds2[0]
    print(f"MultiHorizonDataset x: {x2.shape}  y: {y2.shape}")  # (48,12) (3,)

    train_l, val_l, test_l = make_loaders(
        df, feats, "irradiance", input_window=48, horizon=1, batch_size=32
    )
    xb, yb = next(iter(train_l))
    print(f"Batch              x: {xb.shape}  y: {yb.shape}")  # (32,48,12) (32,1)

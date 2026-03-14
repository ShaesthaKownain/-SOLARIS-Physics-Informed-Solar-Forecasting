"""
data_pipeline.py
================
Downloads solar and meteorological data from the NASA POWER API,
converts it to a clean hourly pandas DataFrame, handles missing values,
and normalises features for model training.

NASA POWER API docs: https://power.larc.nasa.gov/api/pages/
"""

import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os
import json
import time

# ── Constants ────────────────────────────────────────────────────────────────
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"

PARAMETERS = [
    "ALLSKY_SFC_SW_DWN",   # Global Horizontal Irradiance  [W/m²]  ← TARGET
    "T2M",                  # 2-m air temperature            [°C]
    "RH2M",                 # 2-m relative humidity          [%]
    "WS2M",                 # 2-m wind speed                 [m/s]
    "CLOUD_AMT",            # Cloud amount                   [%]
]

RENAME_MAP = {
    "ALLSKY_SFC_SW_DWN": "irradiance",
    "T2M":               "temperature",
    "RH2M":              "humidity",
    "WS2M":              "wind_speed",
    "CLOUD_AMT":         "cloud_cover",
}

# NASA POWER fill value for missing data
NASA_FILL_VALUE = -999.0


# ── Download ─────────────────────────────────────────────────────────────────
def download_nasa_power(
    lat: float,
    lon: float,
    start_year: int,
    end_year: int,
    cache_path: str = "nasa_power_raw.json",
) -> dict:
    """
    Download hourly data from NASA POWER for a lat/lon point and year range.
    Results are cached to disk to avoid repeated API calls.

    Parameters
    ----------
    lat, lon        : Decimal degrees (WGS-84)
    start_year      : First year to fetch (e.g. 2018)
    end_year        : Last  year to fetch (e.g. 2023)
    cache_path      : Local file path for caching the raw JSON response

    Returns
    -------
    dict : Raw JSON response from NASA POWER
    """
    if os.path.exists(cache_path):
        print(f"[data_pipeline] Loading cached data from {cache_path}")
        with open(cache_path) as f:
            return json.load(f)

    params = {
        "parameters":  ",".join(PARAMETERS),
        "community":   "RE",                    # Renewable Energy community
        "longitude":   lon,
        "latitude":    lat,
        "start":       f"{start_year}0101",
        "end":         f"{end_year}1231",
        "format":      "JSON",
        "time-standard": "UTC",
    }

    print(f"[data_pipeline] Downloading NASA POWER data "
          f"({start_year}–{end_year}) for ({lat}, {lon}) …")
    
    # NASA POWER sometimes rate-limits; retry up to 3 times
    for attempt in range(1, 4):
        try:
            resp = requests.get(NASA_POWER_URL, params=params, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            with open(cache_path, "w") as f:
                json.dump(data, f)
            print(f"[data_pipeline] Download complete. Cached → {cache_path}")
            return data
        except requests.RequestException as exc:
            print(f"[data_pipeline] Attempt {attempt}/3 failed: {exc}")
            if attempt < 3:
                time.sleep(10 * attempt)
            else:
                raise


# ── Parse ─────────────────────────────────────────────────────────────────────
def parse_nasa_power(raw: dict) -> pd.DataFrame:
    """
    Convert raw NASA POWER JSON → clean hourly pandas DataFrame.

    The API returns a nested dict:
        raw['properties']['parameter'][PARAM_NAME][YYYYMMDDHH] = value

    Returns
    -------
    pd.DataFrame with DatetimeIndex (UTC, hourly) and one column per parameter.
    """
    param_data = raw["properties"]["parameter"]

    frames = {}
    for param, values in param_data.items():
        series = pd.Series(values, name=RENAME_MAP.get(param, param))
        frames[RENAME_MAP.get(param, param)] = series

    df = pd.DataFrame(frames)

    # Index: NASA uses 'YYYYMMDDHH' strings (hour in 0–23)
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H", utc=True)
    df = df.sort_index()

    return df


# ── Clean ─────────────────────────────────────────────────────────────────────
def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Replace NASA fill values (−999) with NaN
    2. Clip physical bounds
    3. Resample to ensure a complete hourly grid (fills gaps)
    4. Interpolate remaining NaNs (linear, limit 3 h)
    5. Forward/back-fill any residual NaNs at edges
    """
    df = df.copy()

    # Step 1 – replace NASA sentinel
    df.replace(NASA_FILL_VALUE, np.nan, inplace=True)

    # Step 2 – physical bounds
    df["irradiance"]  = df["irradiance"].clip(lower=0.0)      # can't be negative
    df["humidity"]    = df["humidity"].clip(0.0, 100.0)
    df["cloud_cover"] = df["cloud_cover"].clip(0.0, 100.0)
    df["wind_speed"]  = df["wind_speed"].clip(lower=0.0)

    # Step 3 – ensure complete hourly DatetimeIndex
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="1h", tz="UTC")
    df = df.reindex(full_index)

    # Step 4 – interpolate gaps ≤ 3 h linearly
    df.interpolate(method="time", limit=3, inplace=True)

    # Step 5 – edge fill
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    missing_pct = df.isna().mean() * 100
    if missing_pct.max() > 0:
        print(f"[data_pipeline] Residual NaN %:\n{missing_pct[missing_pct > 0]}")

    return df


# ── Feature Engineering ───────────────────────────────────────────────────────
def add_time_features(df: pd.DataFrame, lat: float) -> pd.DataFrame:
    """
    Append cyclical time features and a clear-sky physics baseline.

    Features added
    --------------
    hour_sin / hour_cos        : Cyclical hour-of-day (period 24)
    doy_sin  / doy_cos         : Cyclical day-of-year (period 365.25)
    month_sin / month_cos      : Cyclical month (period 12)
    clear_sky_ghi              : Ineichen simplified clear-sky model [W/m²]
                                 Used as physics embedding in the model.
    """
    df = df.copy()
    idx = df.index

    # ── Cyclical encodings ──
    hour      = idx.hour
    doy       = idx.dayofyear
    month     = idx.month

    df["hour_sin"]  = np.sin(2 * np.pi * hour  / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * hour  / 24)
    df["doy_sin"]   = np.sin(2 * np.pi * doy   / 365.25)
    df["doy_cos"]   = np.cos(2 * np.pi * doy   / 365.25)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    # ── Solar zenith angle (degrees) ──
    lat_r   = np.deg2rad(lat)
    decl    = np.deg2rad(23.45 * np.sin(np.deg2rad(360 / 365 * (doy - 81))))
    ha_deg  = (hour - 12) * 15                     # hour angle in degrees
    ha_r    = np.deg2rad(ha_deg)
    cos_zen = (np.sin(lat_r) * np.sin(decl)
               + np.cos(lat_r) * np.cos(decl) * np.cos(ha_r))
    cos_zen = np.clip(cos_zen, 0.0, 1.0)           # night → 0

    df["cos_zenith"] = cos_zen                     # kept as a feature

    # ── Simplified clear-sky GHI (Ineichen-style, no aerosol) ──
    I0 = 1361.0   # solar constant  [W/m²]
    df["clear_sky_ghi"] = I0 * cos_zen             # upper-bound physics baseline

    return df


# ── Normalisation ─────────────────────────────────────────────────────────────
def normalise(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "irradiance",
    scaler_dir: str = "scalers",
) -> tuple[pd.DataFrame, StandardScaler, StandardScaler]:
    """
    Fit StandardScalers on training data and transform.

    Returns
    -------
    df_scaled       : DataFrame with normalised columns in-place
    feat_scaler     : fitted scaler for feature columns
    target_scaler   : fitted scaler for target column (needed to invert predictions)
    """
    os.makedirs(scaler_dir, exist_ok=True)

    feat_scaler   = StandardScaler()
    target_scaler = StandardScaler()

    df = df.copy()
    df[feature_cols]      = feat_scaler.fit_transform(df[feature_cols])
    df[[target_col]]      = target_scaler.fit_transform(df[[target_col]])

    joblib.dump(feat_scaler,   os.path.join(scaler_dir, "feat_scaler.pkl"))
    joblib.dump(target_scaler, os.path.join(scaler_dir, "target_scaler.pkl"))

    print(f"[data_pipeline] Scalers saved to {scaler_dir}/")
    return df, feat_scaler, target_scaler


# ── Full pipeline ─────────────────────────────────────────────────────────────
def build_dataset(
    lat: float         = 28.6,
    lon: float         = 77.2,
    start_year: int    = 2018,
    end_year: int      = 2023,
    cache_path: str    = "nasa_power_raw.json",
    scaler_dir: str    = "scalers",
) -> tuple[pd.DataFrame, list[str], str, StandardScaler, StandardScaler]:
    """
    End-to-end pipeline: download → parse → clean → feature engineering
    → normalise.

    Returns
    -------
    df_scaled     : normalised DataFrame
    feature_cols  : list of input feature column names
    target_col    : name of the target column ('irradiance')
    feat_scaler   : fitted feature StandardScaler
    target_scaler : fitted target StandardScaler
    """
    raw        = download_nasa_power(lat, lon, start_year, end_year, cache_path)
    df         = parse_nasa_power(raw)
    df         = clean_dataframe(df)
    df         = add_time_features(df, lat)

    target_col   = "irradiance"
    feature_cols = [
        "temperature", "humidity", "wind_speed", "cloud_cover",
        "hour_sin", "hour_cos", "doy_sin", "doy_cos",
        "month_sin", "month_cos", "cos_zenith", "clear_sky_ghi",
    ]

    df_scaled, feat_scaler, target_scaler = normalise(
        df, feature_cols, target_col, scaler_dir
    )

    print(f"[data_pipeline] Final dataset: {len(df_scaled):,} hourly rows, "
          f"{len(feature_cols)} features + 1 target")
    return df_scaled, feature_cols, target_col, feat_scaler, target_scaler


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df, feats, target, _, _ = build_dataset()
    print(df.head())
    print(df.describe())

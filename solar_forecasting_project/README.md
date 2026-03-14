# SOLARIS 🌞
## Solar Irradiance Forecasting via Physics-Informed Temporal Transformers

> Predict solar irradiance 1h, 6h, and 24h ahead using historical weather data
> with physics constraints that enforce daylight cycle realism.

---

## Project Structure

```
solar_forecasting_project/
│
├── data_pipeline.py       # NASA POWER API download, cleaning, feature engineering
├── dataset.py             # PyTorch Dataset + DataLoader factory
├── model_transformer.py   # SOLARIS Transformer + LSTM / Linear baselines
├── physics_loss.py        # Physics-informed loss (night + envelope penalties)
├── train.py               # Training loop, early stopping, LR scheduler
├── evaluate.py            # Metrics: RMSE, MAE, MAPE, R², Skill Score
├── visualization.py       # 6 publication-quality plots
├── main.py                # Single entry point for the full pipeline
└── requirements.txt
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install torch numpy pandas scikit-learn requests matplotlib scipy joblib
```

### 2. Run with real NASA POWER data
```bash
python main.py --horizon 1 --epochs 100
```

### 3. Run smoke test (no internet / no GPU needed)
```bash
python main.py --smoke-test --epochs 10
```

### 4. Evaluate only (after training)
```bash
python main.py --skip-train
```

---

## Architecture

### SOLARIS Temporal Transformer

```
Input (B, T=48, F=12)
        │
        ▼
┌─────────────────────────────┐
│  Physics-Aware Projection   │  ← Splits features into physics stream
│  clear_sky_ghi + cos_zenith │    (clear-sky model) and data stream
│  → d_model/2 each           │    concatenated to d_model
└────────────┬────────────────┘
             │
        + Positional Encoding (sinusoidal)
             │
        ┌────▼────┐
        │ Encoder │  × N layers
        │  Layer  │
        │ ┌─────┐ │
        │ │ MHA │ │  Multi-Head Self-Attention
        │ └──┬──┘ │
        │  Add&Norm
        │ ┌──▼──┐ │
        │ │ FFN │ │  GELU Feed-Forward
        │ └──┬──┘ │
        │  Add&Norm
        └────┬────┘
             │
     Global Average Pool  →  (B, d_model)
             │
        Projection Head  →  (B, 1)
```

### Physics-Informed Loss

```
L_total = MSE(ŷ, y)
        + λ_night    × mean(ReLU(ŷ))            for night samples
        + λ_envelope × mean(ReLU(ŷ - GHI_cs))   for envelope violations
```

Where `GHI_cs = I₀ × cos(θ_zenith)` is the clear-sky upper bound.

---

## Features

| Feature         | Description                          | Source          |
|----------------|--------------------------------------|-----------------|
| irradiance      | Global Horizontal Irradiance [W/m²]  | NASA POWER (target) |
| temperature     | 2-m air temperature [°C]             | NASA POWER      |
| humidity        | 2-m relative humidity [%]            | NASA POWER      |
| wind_speed      | 2-m wind speed [m/s]                 | NASA POWER      |
| cloud_cover     | Cloud amount [%]                     | NASA POWER      |
| hour_sin/cos    | Cyclical hour-of-day encoding        | Computed        |
| doy_sin/cos     | Cyclical day-of-year encoding        | Computed        |
| month_sin/cos   | Cyclical month encoding              | Computed        |
| cos_zenith      | Solar zenith angle cosine            | Computed        |
| clear_sky_ghi   | Ineichen clear-sky GHI [W/m²]        | pvlib formula   |

---

## Outputs

After running `main.py`, the `outputs/` directory contains:

| File                     | Description                              |
|--------------------------|------------------------------------------|
| `SOLARIS_best.pt`        | Best SOLARIS checkpoint                  |
| `LSTM_best.pt`           | Best LSTM checkpoint                     |
| `VanillaTransformer_best.pt` | Best Vanilla Transformer checkpoint  |
| `Linear_best.pt`         | Best Linear baseline checkpoint          |
| `metrics.json`           | All model metrics (RMSE, MAE, MAPE, R², Skill) |
| `predicted_vs_true.png`  | Time-series overlay plot                 |
| `training_curves.png`    | Loss curves for all models               |
| `error_distribution.png` | Residual histograms + KDE                |
| `scatter_plot.png`       | Predicted vs. true scatter               |
| `metrics_radar.png`      | Radar chart comparison                   |
| `diurnal_error.png`      | MAE by hour of day (physics check)       |

---

## Configuration

Edit the `DEFAULT_CFG` dict in `train.py` or pass CLI flags:

| Parameter       | Default | Description                        |
|-----------------|---------|------------------------------------|
| `--horizon`     | 1       | Forecast horizon: 1, 6, or 24 hours |
| `--epochs`      | 100     | Max training epochs                |
| `--lr`          | 1e-3    | Learning rate                      |
| `--batch-size`  | 64      | Batch size                         |
| `--output`      | outputs | Output directory                   |
| `--smoke-test`  | False   | Use synthetic data (no API needed) |
| `--skip-train`  | False   | Evaluate only (needs checkpoints)  |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{solaris2025,
  title  = {SOLARIS: Solar Irradiance Forecasting via Physics-Informed Temporal Transformers},
  year   = {2025},
  note   = {Research prototype}
}
```

---

## License

MIT License. Data sourced from NASA POWER (public domain).

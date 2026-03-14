"""
visualization.py
================
Publication-quality plots for SOLARIS results.

Plots generated
───────────────
  1. predicted_vs_true.png   — Time-series overlay (3-day window)
  2. training_curves.png     — Loss curves for all models
  3. error_distribution.png  — Residual histograms + KDE
  4. scatter_plot.png        — Predicted vs. true scatter
  5. metrics_radar.png       — Radar chart comparing all models
  6. diurnal_error.png       — Mean error by hour-of-day (physics check)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde


# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
    "savefig.dpi":       200,
    "savefig.bbox":      "tight",
})

MODEL_COLORS = {
    "SOLARIS":           "#1A5276",
    "VanillaTransformer":"#2E86C1",
    "LSTM":              "#E67E22",
    "Linear":            "#7D3C98",
    "True":              "#2ECC71",
    "Persistence":       "#95A5A6",
}


# ── 1. Predicted vs. True time-series ─────────────────────────────────────────
def plot_predictions_vs_true(
    predictions: dict,
    n_hours:     int   = 72,
    save_path:   str   = "outputs/predicted_vs_true.png",
):
    """
    Overlay predicted and true irradiance for the first n_hours of the test set.
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    # True values (same for all models)
    first_model = next(iter(predictions))
    y_true = predictions[first_model]["true"][:n_hours]
    t = np.arange(len(y_true))

    ax.fill_between(t, y_true, alpha=0.15, color=MODEL_COLORS["True"], label="_nolegend_")
    ax.plot(t, y_true, color=MODEL_COLORS["True"], linewidth=2.0, label="True GHI", zorder=5)

    for name, data in predictions.items():
        y_pred = data["pred"][:n_hours]
        ax.plot(t, y_pred,
                color     = MODEL_COLORS.get(name, "#333333"),
                linewidth = 1.4,
                alpha     = 0.85,
                linestyle = "--" if name != "SOLARIS" else "-",
                label     = name)

    ax.set_xlabel("Hours (test set)")
    ax.set_ylabel("Irradiance (W/m²)")
    ax.set_title(f"Solar Irradiance Forecast — First {n_hours} Hours of Test Set")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(0, len(y_true) - 1)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"[viz] Saved → {save_path}")


# ── 2. Training loss curves ────────────────────────────────────────────────────
def plot_training_curves(
    history_dir: str = "outputs",
    save_path:   str = "outputs/training_curves.png",
):
    """
    Plot train and val total loss for all models from saved JSON history files.
    """
    model_names = ["SOLARIS", "VanillaTransformer", "LSTM", "Linear"]
    fig, axes = plt.subplots(1, len(model_names), figsize=(16, 4), sharey=False)

    for ax, name in zip(axes, model_names):
        hist_path = os.path.join(history_dir, f"{name}_history.json")
        if not os.path.exists(hist_path):
            ax.set_visible(False)
            continue

        with open(hist_path) as f:
            hist = json.load(f)

        epochs = range(1, len(hist["train_total"]) + 1)
        color  = MODEL_COLORS.get(name, "#333333")

        ax.plot(epochs, hist["train_total"], color=color, linewidth=1.5,
                label="Train", alpha=0.9)
        ax.plot(epochs, hist["val_total"],   color=color, linewidth=1.5,
                label="Val", linestyle="--", alpha=0.9)

        ax.set_title(name, color=color, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss" if ax == axes[0] else "")
        ax.legend(fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        # Annotate best val
        best_val = min(hist["val_total"])
        best_ep  = hist["val_total"].index(best_val) + 1
        ax.axvline(best_ep, color=color, alpha=0.3, linestyle=":")
        ax.annotate(f"best\n{best_val:.3f}",
                    xy=(best_ep, best_val), fontsize=7, color=color,
                    ha="left", va="bottom")

    fig.suptitle("Training Loss Curves — All Models", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[viz] Saved → {save_path}")


# ── 3. Error distribution ──────────────────────────────────────────────────────
def plot_error_distribution(
    predictions: dict,
    save_path:   str = "outputs/error_distribution.png",
):
    """
    Residual histograms + KDE for each model.
    """
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, predictions.items()):
        errors = data["pred"] - data["true"]
        color  = MODEL_COLORS.get(name, "#333333")

        ax.hist(errors, bins=60, color=color, alpha=0.55, density=True,
                edgecolor="white", linewidth=0.3)

        # KDE overlay
        kde = gaussian_kde(errors, bw_method=0.3)
        x   = np.linspace(errors.min(), errors.max(), 300)
        ax.plot(x, kde(x), color=color, linewidth=2)

        ax.axvline(0, color="black", linewidth=1, linestyle="--", alpha=0.6)
        ax.set_title(name, color=color, fontweight="bold")
        ax.set_xlabel("Residual (W/m²)")
        ax.set_ylabel("Density" if ax == axes[0] else "")

        # Stats annotation
        ax.annotate(
            f"μ={errors.mean():.1f}\nσ={errors.std():.1f}",
            xy=(0.97, 0.97), xycoords="axes fraction",
            fontsize=8, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
        )

    fig.suptitle("Residual Error Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[viz] Saved → {save_path}")


# ── 4. Scatter: predicted vs true ─────────────────────────────────────────────
def plot_scatter(
    predictions: dict,
    save_path:   str = "outputs/scatter_plot.png",
):
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, data) in zip(axes, predictions.items()):
        y_true = data["true"]
        y_pred = data["pred"]
        color  = MODEL_COLORS.get(name, "#333333")

        # Subsample if large (for speed)
        idx = np.random.choice(len(y_true), min(len(y_true), 3000), replace=False)
        ax.scatter(y_true[idx], y_pred[idx], alpha=0.25, s=6, color=color)

        # 1:1 line
        lim = max(y_true.max(), y_pred.max())
        ax.plot([0, lim], [0, lim], "k--", linewidth=1, alpha=0.6)

        ax.set_xlabel("True GHI (W/m²)")
        ax.set_ylabel("Predicted GHI (W/m²)" if ax == axes[0] else "")
        ax.set_title(name, color=color, fontweight="bold")
        ax.set_xlim(0, lim * 1.05)
        ax.set_ylim(0, lim * 1.05)

    fig.suptitle("Predicted vs. True Irradiance", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[viz] Saved → {save_path}")


# ── 5. Metrics radar chart ─────────────────────────────────────────────────────
def plot_metrics_radar(
    metrics:   dict,
    save_path: str = "outputs/metrics_radar.png",
):
    """
    Radar chart comparing models across normalised metrics.
    Higher is better for all axes (RMSE and MAE inverted).
    """
    from matplotlib.patches import FancyArrowPatch

    # Collect raw values
    categories = ["1-RMSE_n", "1-MAE_n", "1-MAPE_n", "R²", "Skill_n"]
    n_cat      = len(categories)

    # Normalise per metric across models (0–1 range)
    raw = {k: np.array([v["RMSE"], v["MAE"], v["MAPE"], v["R2"], v["Skill"]])
           for k, v in metrics.items() if v}

    all_vals  = np.array(list(raw.values()))    # (n_models, 5)
    col_min   = all_vals.min(axis=0)
    col_max   = all_vals.max(axis=0)
    col_range = np.where(col_max - col_min < 1e-6, 1.0, col_max - col_min)

    norm = {}
    for name, vals in raw.items():
        n = (vals - col_min) / col_range                   # 0–1
        # For RMSE, MAE, MAPE: lower is better → invert
        n[0] = 1 - n[0]
        n[1] = 1 - n[1]
        n[2] = 1 - n[2]
        norm[name] = n

    # Radar setup
    angles = np.linspace(0, 2 * np.pi, n_cat, endpoint=False).tolist()
    angles += angles[:1]   # close the polygon

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for name, vals in norm.items():
        v = vals.tolist() + vals[:1].tolist()
        color = MODEL_COLORS.get(name, "#333333")
        ax.plot(angles, v, color=color, linewidth=2, label=name)
        ax.fill(angles, v, color=color, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], size=7)
    ax.set_title("Model Performance Radar\n(Higher = Better)", pad=20,
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[viz] Saved → {save_path}")


# ── 6. Diurnal error profile (physics validation) ─────────────────────────────
def plot_diurnal_error(
    predictions: dict,
    save_path:   str = "outputs/diurnal_error.png",
):
    """
    Mean absolute error by hour-of-day.
    A physics-informed model should show lower night-time errors
    (it correctly predicts ≈0 at night instead of positive values).
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    hours   = np.arange(24)

    for name, data in predictions.items():
        n = len(data["true"])
        # Align hour index with test set offset
        # Approximate: assume test set starts at hour 0
        hour_idx = np.arange(n) % 24
        mae_by_hour = [
            np.mean(np.abs(data["pred"][hour_idx == h] - data["true"][hour_idx == h]))
            if (hour_idx == h).sum() > 0 else np.nan
            for h in hours
        ]
        ax.plot(hours, mae_by_hour,
                color     = MODEL_COLORS.get(name, "#333333"),
                marker    = "o",
                markersize= 4,
                linewidth = 1.5,
                label     = name)

    ax.set_xlabel("Hour of Day (UTC)")
    ax.set_ylabel("Mean Absolute Error (W/m²)")
    ax.set_title("MAE by Hour of Day — Physics Constraint Validation")
    ax.set_xticks(hours)
    ax.axvspan(0, 5, alpha=0.05, color="navy", label="Night hours")
    ax.axvspan(20, 23, alpha=0.05, color="navy")
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[viz] Saved → {save_path}")


# ── Master plot function ───────────────────────────────────────────────────────
def generate_all_plots(
    predictions: dict,
    metrics:     dict,
    output_dir:  str = "outputs",
):
    """
    Generate all six plots and save them to output_dir.
    Call this after evaluate_all() returns its results dict.
    """
    os.makedirs(output_dir, exist_ok=True)

    plot_predictions_vs_true(
        predictions,
        n_hours   = 72,
        save_path = os.path.join(output_dir, "predicted_vs_true.png"),
    )
    plot_training_curves(
        history_dir = output_dir,
        save_path   = os.path.join(output_dir, "training_curves.png"),
    )
    plot_error_distribution(
        predictions,
        save_path = os.path.join(output_dir, "error_distribution.png"),
    )
    plot_scatter(
        predictions,
        save_path = os.path.join(output_dir, "scatter_plot.png"),
    )
    plot_metrics_radar(
        metrics,
        save_path = os.path.join(output_dir, "metrics_radar.png"),
    )
    plot_diurnal_error(
        predictions,
        save_path = os.path.join(output_dir, "diurnal_error.png"),
    )
    print(f"\n[viz] All plots saved to {output_dir}/")

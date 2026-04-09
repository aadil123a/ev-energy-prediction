"""
EV Energy Prediction — main entry point

Usage:
    python main.py                              # full pipeline
    python main.py --speed 80 --accel 0.5      # single prediction
"""

import argparse
import logging
import os

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd

from src.data_loader import load_all_cycles, summarise_cycles
from src.feature_engineering import add_features, cycle_summary
from src.model import train_model, evaluate, feature_importance, predict_single

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── EPA published figures for Tesla Model 3 SR (2023) — our validation target ─
# Source: fueleconomy.gov
EPA_PUBLISHED = {
    "udds" : {"wh_per_mile": 120, "label": "City (EPA)"},
    "hwfet": {"wh_per_mile": 112, "label": "Highway (EPA)"},
}


def print_results(cycle_metrics: dict, model_metrics: dict, cv_scores) -> None:
    print("\n" + "═" * 55)
    print("  PHYSICS MODEL — CYCLE EFFICIENCY SUMMARY")
    print("═" * 55)
    print(f"  {'Cycle':<10} {'Wh/km':>8} {'Wh/mi':>8} {'Distance km':>12}")
    print("─" * 55)
    for cycle, m in cycle_metrics.items():
        print(f"  {cycle.upper():<10} {m['wh_per_km']:>8.1f} "
              f"{m['wh_per_mile']:>8.1f} {m['total_distance_km']:>12.2f}")

    print("\n" + "═" * 55)
    print("  ML MODEL — EVALUATION ON HWFET (unseen cycle)")
    print("═" * 55)
    print(f"  {'R² (HWFET test)':<35} {model_metrics['r2']:>8}")
    print(f"  {'MAE (Wh/km)':<35} {model_metrics['mae']:>8}")
    print(f"  {'RMSE (Wh/km)':<35} {model_metrics['rmse']:>8}")
    print(f"  {'CV R² mean (5-fold, train set)':<35} {cv_scores.mean():>8.4f}")
    print(f"  {'CV R² std':<35} {cv_scores.std():>8.4f}")
    print("═" * 55)

    print("\n  VALIDATION vs EPA PUBLISHED (Tesla Model 3 SR)")
    print("─" * 55)
    for cycle, pub in EPA_PUBLISHED.items():
        if cycle in cycle_metrics:
            our  = cycle_metrics[cycle]["wh_per_mile"]
            epa  = pub["wh_per_mile"]
            diff = ((our - epa) / epa) * 100
            print(f"  {cycle.upper():<10} ours={our:.0f} Wh/mi  "
                  f"EPA={epa} Wh/mi  diff={diff:+.1f}%")
    print("═" * 55 + "\n")


def save_plots(cycles_raw, cycles_feat, model, scaler, model_metrics, cv_scores):
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("EV Energy Prediction — Physics + ML Analysis", fontsize=14, fontweight="bold")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    colors = {"udds": "#1f77b4", "hwfet": "#2ca02c", "us06": "#ff7f0e"}

    # ── Plot 1: All three speed profiles ─────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    for name, df in cycles_raw.items():
        ax1.plot(df["time_s"], df["speed_kmh"],
                 label=name.upper(), color=colors[name], linewidth=0.8, alpha=0.85)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Speed (km/h)")
    ax1.set_title("EPA Drive Cycle Speed Profiles")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ── Plot 2: Power breakdown (UDDS) ────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    udds = cycles_feat["udds"]
    power_cols  = ["drag_power_w", "roll_power_w", "inertia_power_w", "hvac_power_w"]
    power_means = [udds[c].mean() for c in power_cols]
    power_labels = ["Aero drag", "Rolling", "Inertia", "HVAC"]
    ax2.barh(power_labels, power_means, color=["#d62728","#9467bd","#8c564b","#e377c2"])
    ax2.set_xlabel("Mean power (W)")
    ax2.set_title("Avg Power Breakdown\n(UDDS cycle)")
    ax2.grid(True, alpha=0.3, axis="x")

    # ── Plot 3: Predicted vs Actual (HWFET) ───────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    y_test = model_metrics["y_test"]
    y_pred = model_metrics["y_pred"]
    ax3.scatter(y_test, y_pred, alpha=0.3, s=10, color=colors["hwfet"])
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax3.plot(lims, lims, "r--", linewidth=1, label="Perfect")
    ax3.set_xlabel("Actual Wh/km")
    ax3.set_ylabel("Predicted Wh/km")
    ax3.set_title(f"Predicted vs Actual\nHWFET  R²={model_metrics['r2']}")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # ── Plot 4: Feature importance ────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    imp = feature_importance(model)
    ax4.barh(imp.index, imp.values, color="#17becf")
    ax4.set_xlabel("Absolute coefficient (scaled)")
    ax4.set_title("Feature Importance\n(scaled coefficients)")
    ax4.grid(True, alpha=0.3, axis="x")

    # ── Plot 5: CV scores ─────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    bars  = ax5.bar(folds, cv_scores, color="#bcbd22", edgecolor="white")
    ax5.axhline(cv_scores.mean(), color="red", linestyle="--",
                linewidth=1, label=f"Mean={cv_scores.mean():.3f}")
    ax5.set_ylabel("R²")
    ax5.set_title("5-Fold CV Scores\n(train set: UDDS + US06)")
    ax5.set_ylim(0, 1)
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3, axis="y")

    path = os.path.join(OUTPUT_DIR, "model_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    log.info(f"Plots saved → {path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="EV Energy Prediction")
    parser.add_argument("--speed", type=float, help="Speed km/h for single prediction")
    parser.add_argument("--accel", type=float, default=0.0, help="Acceleration m/s²")
    args = parser.parse_args()

    # ── Load data ─────────────────────────────────────────────────────────────
    log.info("Loading EPA drive cycles...")
    cycles_raw = load_all_cycles()

    summary = summarise_cycles(cycles_raw)
    print("\n" + summary.to_string(index=False) + "\n")

    # ── Feature engineering ───────────────────────────────────────────────────
    log.info("Engineering physics features...")
    cycles_feat = {name: add_features(df) for name, df in cycles_raw.items()}

    # Cycle-level efficiency summary
    cycle_metrics = {name: cycle_summary(df) for name, df in cycles_feat.items()}

    # ── Train on UDDS + US06, test on HWFET ──────────────────────────────────
    log.info("Training on UDDS + US06, evaluating on HWFET...")
    train_df = pd.concat([cycles_feat["udds"], cycles_feat["us06"]], ignore_index=True)
    test_df  = cycles_feat["hwfet"]

    model, scaler, cv_scores = train_model(train_df)
    model_metrics = evaluate(model, scaler, test_df)

    # ── Results ───────────────────────────────────────────────────────────────
    print_results(cycle_metrics, model_metrics, cv_scores)

    # ── Plots ─────────────────────────────────────────────────────────────────
    log.info("Saving plots...")
    save_plots(cycles_raw, cycles_feat, model, scaler, model_metrics, cv_scores)

    # ── Single prediction ─────────────────────────────────────────────────────
    if args.speed is not None:
        result = predict_single(model, scaler,
                                speed_kmh=args.speed,
                                acceleration_ms2=args.accel)
        print(f"  Prediction: speed={args.speed} km/h, accel={args.accel} m/s²")
        print(f"  → Estimated efficiency: {result} Wh/km\n")


if __name__ == "__main__":
    main()

"""
Generates high-DPI editorial matplotlib charts from real Kaggle GPU run outputs (`metrics.json`,
`anti_abuse_manifold.json`, `edge_adoption_model.json`) into `D:\\kaggle\\writeup\\figures\\`.
"""

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ARTIFACTS = Path(r"D:\kaggle\artifacts\kaggle_run")
FIG_DIR = Path(r"D:\kaggle\writeup\figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#FFFBF4",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#D6CFC2",
    "axes.labelcolor": "#0F2F28",
    "xtick.color": "#374151",
    "ytick.color": "#374151",
    "text.color": "#0F2F28",
    "font.size": 10,
})


def main():
    metrics_path = ARTIFACTS / "metrics.json"
    if not metrics_path.exists():
        print(f"Missing {metrics_path}")
        sys.exit(1)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Figure 1: 5-Rung RescuerID-Grouped Ablation Ladder
    ladder = metrics["adoptionAblationLadder"]
    labels = [r["rung"].split("(")[0].strip() for r in ladder]
    aucs = [r["oofAuc"] for r in ladder]
    colors = ["#DC2626", "#9CA3AF", "#6B7280", "#0D9488", "#0F2F28"]

    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=220)
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, aucs, color=colors[: len(labels)], height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(min(aucs) - 0.05, max(aucs) + 0.04)
    ax.set_xlabel("5-Fold Out-of-Fold ROC-AUC (>100-Day Wait Risk)")
    ax.set_title("RescuerID-Grouped Ablation Ladder (Zero Overlap Across Folds)", fontweight="bold", pad=10)
    for bar, v in zip(bars, aucs):
        ax.text(v + 0.003, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontweight="bold", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_ablation_ladder.png", dpi=220)
    plt.close(fig)

    # Figure 2: Monotone Calibration Curve + Simpson's Paradox Audit
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=220)
    bins = metrics["calibrationBins"]
    px = [b["meanPredicted"] for b in bins]
    py = [b["empiricalRate"] for b in bins]
    ax1.plot([0, 1], [0, 1], "--", color="#9CA3AF", label="Perfect Calibration")
    ax1.plot(px, py, "o-", color="#0D9488", linewidth=2.2, markersize=6, label="FurGood Browser (Platt+Iso)")
    ax1.set_title("10-Bin Probability Calibration Reliability", fontweight="bold")
    ax1.set_xlabel("Predicted P(>100d Wait)")
    ax1.set_ylabel("Observed Long-Stay Rate")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(alpha=0.25)

    conf = metrics["confoundingAudit"]
    strata = [c["stratum"].split("(")[0].strip() for c in conf]
    y_yes = [c["sterilizedYesRate"] for c in conf]
    y_no = [c["sterilizedNoRate"] for c in conf]
    x = np.arange(len(strata))
    w = 0.36
    ax2.bar(x - w / 2, y_yes, width=w, color="#0F2F28", label="Sterilized = Yes")
    ax2.bar(x + w / 2, y_no, width=w, color="#F59E0B", label="Sterilized = No")
    ax2.set_xticks(x)
    ax2.set_xticklabels(strata, rotation=16, ha="right", fontsize=8.5)
    ax2.set_ylabel(">100-Day Wait Rate (%)")
    ax2.set_title("Simpson's Paradox Audit: Stratify by Age!", fontweight="bold")
    ax2.legend(frameon=True)
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_calibration_and_confounding.png", dpi=220)
    plt.close(fig)

    # Figure 3: Unit Economics Scaling Curve ($/month by MAU)
    bom = metrics["unitEconomicsBom"]
    maus = [f"{r['mau'] // 1000}k" if r["mau"] < 1_000_000 else "1M" for r in bom]
    cloud = [r["cloudVlmApiUsd"] for r in bom]
    vps = [r["microVpsUsd"] for r in bom]
    edge = [max(0.1, r["edgeOnnxStaticUsd"]) for r in bom]

    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=220)
    x = np.arange(len(maus))
    ax.plot(x, cloud, "o-", color="#DC2626", linewidth=2.3, label="Cloud VLM API ($0.008/call + nodes)")
    ax.plot(x, vps, "s--", color="#D97706", linewidth=2.0, label="Micro-VPS Self-Hosted CPU")
    ax.plot(x, edge, "^-", color="#0D9488", linewidth=2.6, label="FurGood Browser ONNX/WASM Edge ($0 AI inference)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(maus)
    ax.set_xlabel("Monthly Active Users (MAU)")
    ax.set_ylabel("Monthly Infra Cost (USD, log scale)")
    ax.set_title("Operating Cost Curve: 99%+ Margin Preserved via Client-Side ONNX", fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_unit_economics.png", dpi=220)
    plt.close(fig)

    print("Saved 3 figures to", FIG_DIR)


if __name__ == "__main__":
    main()

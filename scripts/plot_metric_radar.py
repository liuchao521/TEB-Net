"""
Reproduce Figure 7 (left): Multi-metric radar chart on the
IVUS-LP-Seg-FAH internal test set.

Usage:
  1) Directly using Table 3 summary metrics:
     python plot_metric_radar.py --out_path FAH_radar.pdf
  2) Or from a custom CSV (columns: Method, Dice, IoU, Precision, Recall, Specificity):
     python plot_metric_radar.py --csv fah_summary_metrics.csv --out_path FAH_radar.pdf
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METRICS = ["Dice", "IoU", "Precision", "Recall", "Specificity"]

DEFAULT_SCORES = {
    "Ours":         [0.7568, 0.6280, 0.7150, 0.8510, 0.9851],
    "UNet":         [0.7468, 0.6169, 0.6970, 0.8402, 0.9828],
    "UNet++":       [0.7409, 0.6058, 0.6875, 0.8356, 0.9820],
    "Att-UNet":     [0.7297, 0.5936, 0.6627, 0.8598, 0.9827],
    "TransDeepLab": [0.7289, 0.5902, 0.6694, 0.8333, 0.9808],
    "SwinUNet":     [0.7202, 0.5785, 0.6498, 0.8426, 0.9796],
    "MedSAM2":      [0.7111, 0.5790, 0.6994, 0.7628, 0.9823],
    "MedSAM2-UNet": [0.7031, 0.5714, 0.6853, 0.7636, 0.9797],
}


def load_scores(csv_path=None):
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        scores = {}
        for _, row in df.iterrows():
            scores[str(row["Method"])] = [float(row[m]) for m in METRICS]
        return scores
    return DEFAULT_SCORES


def plot_radar(scores, out_path):
    angles = np.linspace(0, 2 * np.pi, len(METRICS), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.5, 5.0), subplot_kw=dict(polar=True), dpi=300)
    for name, vals in scores.items():
        v = vals + vals[:1]
        if name in ("Ours", "TEB-Net"):
            ax.plot(angles, v, color="#d62728", linewidth=2.2, label=name, zorder=10)
            ax.fill(angles, v, color="#d62728", alpha=0.10)
        else:
            ax.plot(angles, v, linewidth=1.2, alpha=0.85, label=name)
            ax.fill(angles, v, alpha=0.04)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(METRICS, fontsize=9)
    ax.set_ylim(0.5, 1.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"], fontsize=7)
    ax.set_title("Multi-Metric Radar", pad=16, fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.08), fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 7 (radar) to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Figure 7 (left): Multi-metric radar chart.")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV with Method and 5 metric columns")
    parser.add_argument("--out_path", type=str, default="FAH_radar.pdf")
    args = parser.parse_args()

    scores = load_scores(args.csv)
    plot_radar(scores, args.out_path)


if __name__ == "__main__":
    main()

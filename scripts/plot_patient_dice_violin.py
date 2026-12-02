

import os
import glob
import argparse
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt


MODELS = [
    "Ours", "UNet", "UNet++", "Att-UNet", "TransDeepLab", "SwinUNet",
    "MedSAM2", "MedSAM2-UNet", "MixTrans", "MHSVM", "MambaUNet",
    "MedVKAN", "TransClaw", "TransUNet", "HRNet", "SegFormer",
    "DeepLabV3+", "SegResNet",
]


def load_mask(path):
    arr = np.array(Image.open(path).convert("L"))
    return arr > 127


def load_prob(path):
    if path.endswith(".npy"):
        prob = np.load(path).astype(np.float32)
    else:
        prob = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return np.clip(prob, 0.0, 1.0)


def find_pred_file(model_patient_dir, stem):
    for ext in (".npy", ".png", ".tif", ".jpg"):
        p = os.path.join(model_patient_dir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def compute_patient_dice(gt_dir, pred_root, models, threshold=0.5):
    patients = sorted([
        d for d in os.listdir(gt_dir)
        if os.path.isdir(os.path.join(gt_dir, d))
    ])
    rows = []

    for model in models:
        model_dir = os.path.join(pred_root, model)
        if not os.path.isdir(model_dir):
            print(f"[Warning] Missing model directory, skipping: {model_dir}")
            continue

        for pid in patients:
            gt_files = sorted(glob.glob(os.path.join(gt_dir, pid, "*.png")))
            frame_dices = []
            for gt_path in gt_files:
                stem = os.path.splitext(os.path.basename(gt_path))[0]
                pred_path = find_pred_file(os.path.join(model_dir, pid), stem)
                if pred_path is None:
                    continue
                gt = load_mask(gt_path)
                if not gt.any():
                    continue  # positive frames only
                prob = load_prob(pred_path)
                pred_bin = prob >= threshold
                inter = np.logical_and(gt, pred_bin).sum()
                denom = gt.sum() + pred_bin.sum()
                frame_dices.append((2.0 * inter) / max(denom, 1))

            if frame_dices:
                rows.append({
                    "model": model,
                    "patient_id": pid,
                    "dice": float(np.mean(frame_dices)),
                })

    return pd.DataFrame(rows)


def plot_violin_box(patient_df, models, out_path):
    valid_models = [m for m in models if m in set(patient_df["model"])]
    if not valid_models:
        raise ValueError("No valid model entries found in patient_df.")

    data = [patient_df.loc[patient_df["model"] == m, "dice"].values for m in valid_models]
    positions = np.arange(1, len(valid_models) + 1)

    fig, ax = plt.subplots(figsize=(14, 4.8), dpi=300)
    colors = plt.cm.tab20(np.linspace(0, 1, len(valid_models)))
    colors[0] = np.array([0.85, 0.25, 0.25, 1.0])  # Ours in red

    vp = ax.violinplot(
        data, positions=positions, widths=0.72,
        showmeans=False, showmedians=False, showextrema=False,
    )
    for body, c in zip(vp["bodies"], colors):
        body.set_facecolor(c)
        body.set_edgecolor("none")
        body.set_alpha(0.45)

    bp = ax.boxplot(
        data, positions=positions, widths=0.22, patch_artist=True,
        medianprops=dict(color="black", linewidth=1.6),
        whiskerprops=dict(color="black", linewidth=1.0),
        capprops=dict(color="black", linewidth=1.0),
        flierprops=dict(marker="o", markersize=3.5, markerfacecolor="none", markeredgecolor="gray"),
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor("black")
        patch.set_linewidth(0.8)

    ax.axhline(np.median(data[0]), linestyle="--", color="gray", linewidth=0.9, alpha=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(valid_models, rotation=35, ha="right", fontsize=8)
    ax.get_xticklabels()[0].set_color("#d62728")
    ax.set_ylabel("Patient-level Dice (positive frames)", fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 6 to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Figure 6: Patient-level Dice violin+box plot.")
    parser.add_argument("--gt_dir", type=str, default=None, help="GT masks dir: gt_dir/<patient_id>/*.png")
    parser.add_argument("--pred_root", type=str, default=None, help="Preds dir: pred_root/<model>/<patient_id>/*.npy|.png")
    parser.add_argument("--csv", type=str, default=None, help="Optional precomputed CSV (model,patient_id,dice)")
    parser.add_argument("--save_csv", type=str, default="fah_patient_dice.csv", help="Path to save computed CSV")
    parser.add_argument("--out_path", type=str, default="FAH_patient_dice_violin.pdf")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.csv and os.path.exists(args.csv):
        df = pd.read_csv(args.csv)
    else:
        if not args.gt_dir or not args.pred_root:
            raise ValueError("Provide either --csv or both --gt_dir and --pred_root.")
        df = compute_patient_dice(args.gt_dir, args.pred_root, MODELS, threshold=args.threshold)
        df.to_csv(args.save_csv, index=False)
        print(f"Saved patient-level Dice CSV to: {args.save_csv}")

    plot_violin_box(df, MODELS, args.out_path)


if __name__ == "__main__":
    main()

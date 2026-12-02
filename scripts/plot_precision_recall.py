

import os
import glob
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


MODELS = [
    "Ours", "TransClaw", "MedSAM2", "UNet++", "TransDeepLab", "SwinUNet",
    "MedSAM2-UNet", "MedVKAN", "MambaUNet", "DeepLabV3+", "Att-UNet",
    "MHSVM", "UNet", "SegFormer", "MixTrans", "HRNet", "TransUNet", "SegResNet",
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


def compute_pr_curves(gt_dir, pred_root, models, num_bins=256):
    patients = sorted([
        d for d in os.listdir(gt_dir)
        if os.path.isdir(os.path.join(gt_dir, d))
    ])
    pr_dict = {}

    for model in models:
        model_dir = os.path.join(pred_root, model)
        if not os.path.isdir(model_dir):
            print(f"[Warning] Missing model directory, skipping: {model_dir}")
            continue

        pos_hist = np.zeros(num_bins, dtype=np.int64)
        neg_hist = np.zeros(num_bins, dtype=np.int64)

        for pid in patients:
            gt_files = sorted(glob.glob(os.path.join(gt_dir, pid, "*.png")))
            for gt_path in gt_files:
                stem = os.path.splitext(os.path.basename(gt_path))[0]
                pred_path = find_pred_file(os.path.join(model_dir, pid), stem)
                if pred_path is None:
                    continue
                gt = load_mask(gt_path)
                prob = load_prob(pred_path)
                bins = np.clip((prob * (num_bins - 1)).astype(np.int32), 0, num_bins - 1)
                pos_hist += np.bincount(bins[gt], minlength=num_bins)
                neg_hist += np.bincount(bins[~gt], minlength=num_bins)

        tp = np.cumsum(pos_hist[::-1])
        fp = np.cumsum(neg_hist[::-1])
        total_pos = max(int(pos_hist.sum()), 1)

        recall = np.concatenate([[0.0], tp / total_pos])
        precision = np.concatenate([[1.0], tp / np.maximum(tp + fp, 1)])
        ap = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))
        pr_dict[model] = (recall, precision, ap)

    return pr_dict


def save_cache(pr_dict, cache_path):
    payload = {}
    for name, (rec, prec, ap) in pr_dict.items():
        payload[f"{name}__rec"] = rec
        payload[f"{name}__prec"] = prec
        payload[f"{name}__ap"] = np.array([ap], dtype=np.float64)
    np.savez_compressed(cache_path, **payload)
    print(f"Saved PR curve cache to: {cache_path}")


def load_cache(cache_path):
    z = np.load(cache_path)
    names = sorted({k.rsplit("__", 1)[0] for k in z.files})
    return {n: (z[f"{n}__rec"], z[f"{n}__prec"], float(z[f"{n}__ap"][0])) for n in names}


def plot_pr_curves(pr_dict, out_path):
    if not pr_dict:
        raise ValueError("No PR curves available to plot.")

    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=300)
    ordered = sorted(pr_dict.items(), key=lambda kv: kv[1][2], reverse=True)

    for name, (rec, prec, ap) in ordered:
        if name in ("Ours", "TEB-Net"):
            ax.plot(rec, prec, color="#d62728", linewidth=2.4,
                    label=f"{name} (AP={ap:.3f})", zorder=10)
        else:
            ax.plot(rec, prec, linewidth=1.1, alpha=0.85,
                    label=f"{name} (AP={ap:.3f})")

    ax.set_xlabel("Recall", fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_title("Precision-Recall Curves", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=7, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 7 (PR curves) to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Figure 7 (right): Pixel-level PR curves.")
    parser.add_argument("--gt_dir", type=str, default=None, help="GT masks dir: gt_dir/<patient_id>/*.png")
    parser.add_argument("--pred_root", type=str, default=None, help="Prob maps dir: pred_root/<model>/<patient_id>/*.npy|.png")
    parser.add_argument("--cache", type=str, default=None, help="Optional precomputed .npz PR cache")
    parser.add_argument("--save_cache", type=str, default="fah_pr_curves.npz")
    parser.add_argument("--out_path", type=str, default="FAH_pr_curve.pdf")
    parser.add_argument("--num_bins", type=int, default=256)
    args = parser.parse_args()

    if args.cache and os.path.exists(args.cache):
        pr_dict = load_cache(args.cache)
    else:
        if not args.gt_dir or not args.pred_root:
            raise ValueError("Provide either --cache or both --gt_dir and --pred_root.")
        pr_dict = compute_pr_curves(args.gt_dir, args.pred_root, MODELS, num_bins=args.num_bins)
        save_cache(pr_dict, args.save_cache)

    plot_pr_curves(pr_dict, args.out_path)


if __name__ == "__main__":
    main()

"""Case-level Dice distributions, segmentation metrics and pixel-level PR curves."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .results import file_sha256, load_result_bundle, summary_rows, write_csv, write_json


def save_figure(fig, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    try:
        for extension in ("png", "svg"):
            fig.savefig(base.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_single_teb_figures(model: dict, summary: dict, output_dir: Path) -> None:
    """Plot one point per positive case and the PR coordinates from this evaluation."""
    training = model["provenance"]["split"] == "train"
    cohort = "Training split" if training else "Test split"
    label = summary["model"]
    title = f"{label}  |  {cohort}"
    color = "#AC462F" if training else "#216780"
    ink, grid = "#22313A", "#DCE2E5"
    values = np.array([row["dice_positive_mean"] for row in model["per_patient"]
                       if row["dice_positive_mean"] is not None])
    curve = model["curves"]
    if not len(values) or curve is None:
        raise ValueError("Figures 6 and 7 require positive cases and a measured PR curve.")
    counts = f"{len(values)} cases with plaque  ·  {summary['n_positive_frames']:,} positive frames"

    fig, ax = plt.subplots(figsize=(5.2, 3.8), layout="constrained")
    ax.set_title(title, loc="left", color=ink, weight="bold", pad=18)
    ax.text(0, 1.01, counts, transform=ax.transAxes, fontsize=9, color=ink)
    if len(values) >= 2 and np.ptp(values) > 0:
        violin = ax.violinplot(values, positions=[0], widths=0.58, showextrema=False)
        violin["bodies"][0].set(facecolor=color, edgecolor=color, alpha=0.25)
    ax.boxplot(values, positions=[0], widths=0.13, patch_artist=True, showfliers=False,
               boxprops={"facecolor": "white", "edgecolor": color},
               medianprops={"color": ink, "linewidth": 1.8},
               whiskerprops={"color": color}, capprops={"color": color})
    ax.scatter(0.36 + np.linspace(-0.055, 0.055, len(values)), values, s=22,
               color=color, edgecolor="white", linewidth=0.5, zorder=3)
    ax.text(0.98, 0.96, f"Case mean   {values.mean():.4f}\nMedian         {np.median(values):.4f}",
            ha="right", va="top", transform=ax.transAxes, fontsize=9, linespacing=1.45)
    ax.set(xlim=(-0.8, 1.0), ylim=(0, 1.02), ylabel="Case-level Dice",
           xticks=[0, 0.36], xticklabels=["Distribution", "Cases"])
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir / "figure_6")

    fig = plt.figure(figsize=(8.6, 3.9), layout="constrained")
    fig.suptitle(f"{title}   ·   {len(values)} cases with plaque", weight="bold", color=ink)
    radar = fig.add_subplot(121, projection="polar")
    pr = fig.add_subplot(122)
    metrics = ("Dice", "IoU", "Precision", "Recall", "Specificity")
    scores = [summary[f"{name.lower()}_positive_mean"] for name in metrics]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    closed = np.r_[angles, angles[0]]
    radar.fill(closed, scores + scores[:1], color=color, alpha=0.12)
    radar.plot(closed, scores + scores[:1], color=color, linewidth=2, marker="o", markersize=3.5)
    radar.set(xticks=angles, xticklabels=[f"{name}\n{score:.3f}" for name, score in zip(metrics, scores)],
              ylim=(0, 1), yticks=[0.25, 0.5, 0.75, 1], yticklabels=["0.25", "0.50", "0.75", "1.00"])
    radar.tick_params(axis="x", labelsize=9, pad=9)
    radar.tick_params(axis="y", labelsize=7, colors="#687780")
    radar.grid(color=grid)
    radar.spines["polar"].set_color(grid)
    radar.set_title("A   Case-mean segmentation metrics", fontsize=11, pad=20)
    pr.step(curve["recall"], curve["precision"], where="post", color=color, linewidth=1.7,
            label=f"{label}   AP {curve['average_precision']:.4f}")
    pr.legend(loc="lower left", frameon=False)
    pr.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    pr.set_title("B   Pixel precision–recall", fontsize=11, pad=10)
    pr.spines[["top", "right"]].set_visible(False)
    pr.grid(color=grid, linewidth=0.6)
    pr.set_axisbelow(True)
    save_figure(fig, output_dir / "figure_7")


def export_b0_differences(bundle: dict, output_dir: Path) -> None:
    models = bundle["models"]
    if "B0" not in models or len(models) < 2:
        return
    fields = ("dice_positive_mean", "recall_positive_mean", "hd95_positive_mean")
    baseline = {(row["site_id"], row["subject_id"]): row for row in models["B0"]["per_patient"]}
    pairs, summary = [], []
    bootstrap = np.random.default_rng(42)
    for name, model in models.items():
        if name == "B0":
            continue
        group = []
        for row in model["per_patient"]:
            key = row["site_id"], row["subject_id"]
            reference = baseline[key]
            record = {"model": name, "site_id": key[0], "subject_id": key[1]}
            for field in fields:
                record[field] = (row[field] - reference[field]
                                 if row[field] is not None and reference[field] is not None else None)
            group.append(record)
        pairs.extend(group)
        for field in fields:
            values = np.array([row[field] for row in group if row[field] is not None])
            if not len(values):
                continue
            low, high = (None, None)
            if len(values) > 3:
                means = bootstrap.choice(values, size=(10000, len(values))).mean(axis=1)
                low, high = (float(value) for value in np.percentile(means, [2.5, 97.5]))
            summary.append({"model": name, "metric": field, "n_cases": len(values),
                            "mean_delta_vs_B0": float(values.mean()), "ci95_low": low, "ci95_high": high})
    write_csv(output_dir / "paired_case_differences_vs_B0.csv", pairs)
    write_csv(output_dir / "paired_summary_vs_B0.csv", summary)


def export_results(paths: list[str | Path], output_dir: str | Path, *, figures: bool = True,
                   paper_layout: bool = False, training_fit: bool = False) -> dict:
    bundle = load_result_bundle(paths, training_fit=training_fit)
    return export_bundle(bundle, paths, output_dir, figures=figures, paper_layout=paper_layout)


def export_bundle(bundle: dict, paths: list[str | Path], output_dir: str | Path, *,
                  figures: bool = True, paper_layout: bool = False) -> dict:
    """Export evaluated models with matched frames and already aggregated patient metrics."""
    output_dir = Path(output_dir)
    pr_present = any(m.get("curves") is not None for m in bundle["models"].values())
    if not pr_present and any((output_dir / name).exists() for name in ("pr.png", "pr.svg", "pr_source.csv")):
        raise ValueError("Stale PR output exists; choose a new output directory")
    summary = summary_rows(bundle)
    patients = [{"model": name, **p} for name, model in bundle["models"].items() for p in model["per_patient"]]
    write_csv(output_dir / "patient_source.csv", patients)
    write_csv(output_dir / "summary.csv", summary)
    write_csv(output_dir / "summary_by_site.csv", summary_rows(bundle, by_site=True))
    write_csv(output_dir / "frame_source.csv", [{"model": name, **p} for name, m in bundle["models"].items() for p in m["per_frame"]])
    export_b0_differences(bundle, output_dir)
    missing = [n for n, m in bundle["models"].items() if m.get("curves") is None]
    provenance = {"input_sha256": [file_sha256(p) for p in paths],
                  "plot_source_sha256": file_sha256(__file__),
                  "models": {n: m["provenance"] for n, m in bundle["models"].items()},
                  "missing_pr": missing, "patient_unit": "site+subject; positive-frame means",
                  "pr_unit": "pooled sampled pixels; AP is average precision, not trapezoidal PR area"}
    if pr_present:
        # Full-threshold PR curves can have millions of rows across the comparison models.
        with (output_dir / "pr_source.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("model", "recall", "precision", "threshold"))
            for name, model in bundle["models"].items():
                curve = model.get("curves")
                if curve:
                    for i, (recall, precision) in enumerate(zip(curve["recall"], curve["precision"])):
                        threshold = curve["thresholds"][i] if i < len(curve["thresholds"]) else None
                        writer.writerow((name, recall, precision, threshold))
    elif (output_dir / "pr_source.csv").exists():
        raise ValueError("Stale PR output exists; choose a new output directory")
    if figures and paper_layout and len(summary) == 1:
        plot_single_teb_figures(next(iter(bundle["models"].values())), summary[0], output_dir)
        provenance["missing_radar"] = []
    elif figures:
        names = list(bundle["models"])
        fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.68), 4), layout="constrained")
        for i, name in enumerate(names, 1):
            values = [p["dice_positive_mean"] for p in bundle["models"][name]["per_patient"] if p["dice_positive_mean"] is not None]
            if not values:
                ax.text(i, 0.5, "No positive patients", rotation=90, ha="center")
                continue
            if len(values) >= 4 and np.ptp(values) > 0:
                ax.violinplot([values], positions=[i], showextrema=False)
            ax.boxplot([values], positions=[i], widths=0.25, showfliers=False)
            # Offset the case markers horizontally to improve visibility.
            ax.scatter(i + np.linspace(-0.12, 0.12, len(values)), values, s=12, alpha=0.7)
        ylabel = "Case-level Dice (positive frames)" if paper_layout else "Patient Dice (positive frames)"
        ax.set(xticks=range(1, len(names) + 1), xticklabels=names, ylabel=ylabel, ylim=(0, 1.02))
        if not paper_layout or len(names) > 1:
            for tick in ax.get_xticklabels():
                tick.set_rotation(38)
                tick.set_horizontalalignment("right")
        save_figure(fig, output_dir / ("figure_6" if paper_layout else "patient_dice"))

        metrics = ("dice", "iou", "precision", "recall", "specificity")
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
        shared_legend = paper_layout and len(names) > 1
        colors = dict(zip(names, plt.get_cmap("tab20").colors))
        if paper_layout:
            fig = plt.figure(figsize=(11, 6.4) if shared_legend else (10, 4.5), layout="constrained")
            grid = fig.add_gridspec(2 if shared_legend else 1, 2,
                                    height_ratios=[4, 1.5] if shared_legend else [1])
            ax = fig.add_subplot(grid[0, 0], projection="polar")
            pr_axis = fig.add_subplot(grid[0, 1])
            if shared_legend:
                legend_axis = fig.add_subplot(grid[1, :])
                legend_axis.axis("off")
        else:
            fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 5))
        skipped = []
        for row in summary:
            values = [row[f"{m}_positive_mean"] for m in metrics]
            if any(v is None for v in values):
                skipped.append(row["model"])
                continue
            ax.plot(np.r_[angles, angles[0]], values + values[:1], label=row["model"],
                    color=colors.get(row["model"]))
        ax.set(xticks=angles, xticklabels=("Dice", "IoU", "Precision", "Recall", "Specificity"), ylim=(0, 1))
        if paper_layout:
            ax.set_title("Segmentation metrics", pad=20)
        if ax.lines and not shared_legend and (not paper_layout or len(ax.lines) > 1):
            if paper_layout:
                ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.12), frameon=False)
            else:
                ax.legend(loc="upper left", bbox_to_anchor=(1.1, 1))
        if not paper_layout:
            save_figure(fig, output_dir / "radar")
        provenance["missing_radar"] = skipped
        if pr_present:
            if paper_layout:
                ax = pr_axis
            else:
                fig, ax = plt.subplots(figsize=(6, 5))
            for name, model in bundle["models"].items():
                curve = model.get("curves")
                if curve:
                    ax.step(curve["recall"], curve["precision"], where="post", color=colors.get(name),
                            label=f"{name}: AP={curve['average_precision']:.3f}")
            ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), title="Pixel precision–recall (recorded sampling)")
            if shared_legend:
                handles, labels = ax.get_legend_handles_labels()
                legend_axis.legend(handles, labels, loc="center", ncol=3, frameon=False)
            else:
                ax.legend()
            save_figure(fig, output_dir / ("figure_7" if paper_layout else "pr"))
        elif paper_layout:
            plt.close(fig)
            raise ValueError("Figure 7 requires a measured precision–recall curve")
        elif any((output_dir / f"pr.{ext}").exists() for ext in ("png", "svg")):
            raise ValueError("Stale PR figure exists; choose a new output directory")
    write_json(output_dir / "provenance.json", provenance)
    return provenance

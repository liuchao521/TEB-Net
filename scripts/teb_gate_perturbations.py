"""Compare B0 under fixed paired IVUS image perturbations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.diagnostics import BranchCapture
from src.analysis.evaluation import binary_logits, load_cohort, patient_key
from src.analysis.model_tools import build_model, check_preprocessing, checked_device
from src.analysis.plots import save_figure
from src.analysis.results import file_sha256, frame_metrics, write_csv, write_json
import matplotlib.pyplot as plt

LEVELS = {"gaussian_noise": (0.02, 0.05, 0.10), "blur": (1., 2., 4.),
          "sector_shadow": (0.2, 0.45, 0.7)}


def perturbations(image: np.ndarray, rng: np.random.Generator):
    noise = rng.normal(size=image.shape).astype(np.float32)
    center = rng.uniform(-np.pi, np.pi)
    yy, xx = np.indices(image.shape, dtype=np.float32)
    angle = np.arctan2(yy - (image.shape[0] - 1) / 2, xx - (image.shape[1] - 1) / 2)
    sector = np.abs((angle - center + np.pi) % (2 * np.pi) - np.pi) <= np.pi / 12
    yield "clean", 0., image
    for value in LEVELS["gaussian_noise"]:
        yield "gaussian_noise", value, np.clip(image + value * noise, 0, 1)
    for value in LEVELS["blur"]:
        yield "blur", value, gaussian_filter(image, sigma=value, mode="reflect")
    for value in LEVELS["sector_shadow"]:
        yield "sector_shadow", value, image * (1 - np.float32(value) * sector)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    device = checked_device(args.device)
    _, rows, dataset, aliases, data_record = load_cohort(args.config, "test")
    model, model_record = build_model("teb_net", args.checkpoint)
    check_preprocessing(model_record, data_record["preprocessing"])
    model.to(device).eval()
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[patient_key(row)].append(index)
    rng = np.random.default_rng(args.seed)
    records = []
    figure_rows = []
    with BranchCapture(model.model.stages[0][0]) as capture, torch.inference_mode():
        for key in sorted(grouped):
            site, subject = aliases[key]
            indices = rng.choice(grouped[key], size=min(4, len(grouped[key])), replace=False)
            for index in sorted(indices):
                sample = dataset[index]
                image, truth = (sample[name][0].numpy() for name in ("image", "mask"))
                is_first_frame = not figure_rows
                panels = []
                for condition, strength, transformed in perturbations(image, rng):
                    capture.clear()
                    tensor = torch.from_numpy(transformed).to(device)[None, None]
                    output = binary_logits(model(tensor), tuple(tensor.shape))
                    score = frame_metrics(output.sigmoid()[0, 0].float().cpu().numpy(), truth, 0.5)
                    gates = capture.weights_by_branch()
                    if condition == "clean":
                        clean_score, clean_gates = score, gates
                    for name, gate in gates.items():
                        records.append({
                            "site_id": site, "subject_id": subject, "frame_idx": rows[index]["frame_idx"],
                            "condition": condition, "strength": strength, "branch": name,
                            "gate_mean": float(gate.mean()),
                            "gate_mean_abs_change": float(np.abs(gate - clean_gates[name]).mean()),
                            **{f"delta_{field}": score[field] - clean_score[field]
                               for field in ("dice", "recall", "hd95")},
                        })
                    if is_first_frame and (condition == "clean" or strength == LEVELS[condition][-1]):
                        panels.append((condition, strength, transformed, dict(gates)))
                if is_first_frame:
                    figure_rows.extend(panels)

    output = args.output_dir
    write_csv(output / "frame_source.csv", records)
    patient_groups = defaultdict(list)
    identifiers = ("site_id", "subject_id", "condition", "strength", "branch")
    value_fields = ("gate_mean", "gate_mean_abs_change", "delta_dice", "delta_recall", "delta_hd95")
    for row in records:
        patient_groups[tuple(row[field] for field in identifiers)].append(row)
    patients = [
        {**dict(zip(identifiers, key)), "n_frames": len(group),
         **{field: float(np.mean([row[field] for row in group])) for field in value_fields}}
        for key, group in patient_groups.items()
    ]
    write_csv(output / "patient_source.csv", patients)
    write_json(output / "provenance.json", {
        **data_record, **model_record, "seed": args.seed, "frames_per_case": 4, "threshold": 0.5,
        "block": "stages.0.0", "levels": LEVELS, "source_sha256": file_sha256(__file__),
        "unit": {"gaussian_noise": "SD on [0,1]", "blur": "sigma in pixels",
                 "sector_shadow": "fractional amplitude reduction in a 30-degree sector"},
    })
    fig, axes = plt.subplots(len(figure_rows), 4, figsize=(12, 3 * len(figure_rows)))
    for axes_row, (condition, strength, image, gates) in zip(axes, figure_rows):
        axes_row[0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes_row[0].set_title(f"{condition} ({strength:g})")
        for axis, (name, gate) in zip(axes_row[1:], gates.items()):
            axis.imshow(gate[..., 0], cmap="viridis", vmin=0, vmax=1)
            axis.set_title(name)
        for axis in axes_row:
            axis.set_axis_off()
    save_figure(fig, output / "gate_maps")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for axis, (condition, levels) in zip(axes, LEVELS.items()):
        for branch in capture.branch_names:
            values = [np.mean([p["gate_mean_abs_change"] for p in patients
                               if p["condition"] == condition and p["strength"] == level
                               and p["branch"] == branch]) for level in levels]
            axis.plot(levels, values, marker="o", label=branch)
        axis.set(xlabel="Perturbation strength", title=condition)
    axes[0].set_ylabel("Case-macro mean absolute gate change")
    axes[-1].legend()
    save_figure(fig, output / "gate_sensitivity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

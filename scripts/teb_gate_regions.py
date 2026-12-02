"""Paired spatial PCF gate analysis on held-out frames from a sampling record."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import json
import sys

import numpy as np
from scipy import ndimage as ndi
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.evaluation import binary_logits, load_cohort, patient_key
from src.analysis.model_tools import build_model, check_preprocessing
from src.analysis.results import file_sha256, write_csv, write_json

BRANCHES = ("Mamba", "Window attention", "TBM")
LABELS = ("High boundary contrast", "Low boundary contrast", "Original ROI", "Speckled ROI")


def pool(image, h, w):
    return image.reshape(h, image.shape[0] // h, w, image.shape[1] // w).mean(axis=(1, 3))


def boundary_groups(image, truth, shape):
    h, w = shape
    mask = pool(truth, h, w) >= 0.5
    gray = ndi.gaussian_filter(pool(image, h, w), 0.75)
    signed = ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)
    normal = np.stack(np.gradient(ndi.gaussian_filter(signed, 1.0)))
    norm = np.linalg.norm(normal, axis=0)
    shift = 1.5 * normal / np.maximum(norm, 1e-8)
    coords = np.indices(shape)
    inside, outside = coords + shift, coords - shift
    contrast = np.abs(ndi.map_coordinates(gray, inside, order=1, mode="nearest")
                      - ndi.map_coordinates(gray, outside, order=1, mode="nearest"))
    band = ndi.binary_dilation(mask) ^ ndi.binary_erosion(mask)
    # Compare two points on opposite sides of the annotated boundary.
    valid = (band & (norm > 1e-8) & ndi.map_coordinates(mask, inside, order=0)
             & ~ndi.map_coordinates(mask, outside, order=0))
    if valid.sum() < 6:
        raise ValueError("Insufficient valid boundary samples")
    low, high = np.quantile(contrast[valid], [1 / 3, 2 / 3])
    if low >= high:
        raise ValueError("Contrast tertiles coincide")
    return mask, valid & (contrast >= high), valid & (contrast <= low)


def add_speckle(image, truth, rng):
    center = np.unravel_index(ndi.distance_transform_edt(truth).argmax(), truth.shape)
    y, x = np.indices(truth.shape)
    distance = np.hypot(y - center[0], x - center[1])
    disk = distance <= 48
    noisy = image.copy()
    noisy[disk] = np.clip(image[disk] * (1 + 0.30 * rng.standard_normal(disk.sum())), 0, 1)
    return noisy, disk, (distance >= 64) & (distance <= 80)


def dice(output, truth):
    pred = output[0, 0].detach().cpu().numpy() >= 0  # sigmoid(logit) >= 0.5
    return float(2 * np.count_nonzero(pred & truth) / (pred.sum() + truth.sum()))


def override_dice(model, blocks, tensor, truth, hook):
    with ExitStack() as override:
        for block in blocks:
            override.enter_context(block.fusion.gate_softmax.register_forward_hook(hook))
        return dice(binary_logits(model(tensor), tuple(tensor.shape)), truth)


def uniform_gate(module, inputs, result):
    return torch.full_like(result, 1 / 3)


def spatial_mean_gate(module, inputs, result):
    return result.mean(dim=(1, 2), keepdim=True).expand_as(result)


def figures(folder, means, first_frame_maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.2, 3.3), layout="constrained")
    matrix = np.stack([means[label] for label in LABELS])
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(3), BRANCHES)
    ax.set_yticks(range(4), LABELS)
    for pos, value in np.ndenumerate(matrix):
        ax.text(pos[1], pos[0], f"{value:.3f}", ha="center", va="center",
                color="white" if value < .50 else "black")
    fig.colorbar(im, ax=ax, label="Case-macro mean gate weight")
    fig.savefig(folder / "region_weights.png", dpi=220)
    plt.close(fig)

    clean, noisy, mask, high, low, roi = first_frame_maps
    fig, axes = plt.subplots(2, 4, figsize=(11.4, 6.0), layout="constrained")
    axes[0, 0].imshow(mask, cmap="Greys", vmin=0, vmax=1)
    axes[0, 0].set_title("Annotated boundary")
    for region, color in [(low, "#4389ff"), (high, "#ff8b38")]:
        y, x = np.where(region)
        axes[0, 0].scatter(x, y, s=4, c=color)
    axes[0, 0].legend(handles=[Line2D([], [], color="#ff8b38", label="High contrast"),
                                Line2D([], [], color="#4389ff", label="Low contrast")],
                      loc="lower left", fontsize=7)
    axes[1, 0].imshow(mask, cmap="Greys", vmin=0, vmax=1)
    axes[1, 0].contour(roi, levels=[0.5], colors=["#fc435b"], linewidths=1)
    axes[1, 0].set_title("Speckle ROI")
    for row, (gates, name) in enumerate([(clean, "Original"), (noisy, "Speckle")]):
        for i, branch in enumerate(BRANCHES):
            ax = axes[row, i + 1]
            scale = ax.imshow(gates[..., i], cmap="viridis", vmin=0, vmax=1)
            ax.contour(mask, levels=[0.5], colors=["white"], linewidths=.55)
            if row == 1:
                ax.contour(roi, levels=[0.5], colors=["#fc435b"], linewidths=.7)
            ax.set_title(f"{name} · {branch}", fontsize=10)
    ys, xs = np.where(mask | roi)
    margin = 12
    for ax in axes.flat:
        ax.set_xlim(max(-.5, xs.min() - margin), min(mask.shape[1] - .5, xs.max() + margin))
        ax.set_ylim(min(mask.shape[0] - .5, ys.max() + margin), max(-.5, ys.min() - margin))
        ax.set_axis_off()
    fig.colorbar(scale, ax=axes[:, 1:].ravel().tolist(), label="Gate weight", shrink=.8)
    fig.savefig(folder / "spatial_gates.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "samples", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    selection = json.loads(args.samples.read_text())
    _, rows, dataset, aliases, cohort = load_cohort(args.config, "test")
    model, weights = build_model("teb_net", str(args.checkpoint))
    check_preprocessing(weights, cohort["preprocessing"])
    if (weights["checkpoint_sha256"] not in (selection["source_checkpoint_sha256"], selection["weights_sha256"])
            or cohort["data_splits_sha256"] != selection["split_sha256"]):
        raise ValueError("Checkpoint/split differs from sampling record")
    indices = {(*aliases[patient_key(r)], r["frame_idx"]): i for i, r in enumerate(rows)}
    model.eval().cuda()
    blocks = [block for stage in model.model.stages for block in stage]
    capture = {}
    rng = np.random.default_rng(42)
    metrics = defaultdict(lambda: defaultdict(list))
    frame_rows = []
    first_frame_maps = None
    ids = [(r["site_id"], r["subject_id"], r["frame_idx"]) for r in selection["samples"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sampled frame")
    with torch.inference_mode(), ExitStack() as stack:
        def record(module, inputs, result):
            capture["g"] = result[0].detach().float().cpu().numpy()
        stack.enter_context(blocks[0].fusion.gate_softmax.register_forward_hook(record))
        for site, subject, frame in ids:
            sample = dataset[indices[site, subject, frame]]
            image = sample["image"][0].numpy()
            truth = sample["mask"][0].numpy().astype(bool)
            if image.shape != (512, 512) or not truth.any() or image.min() < 0 or image.max() > 1:
                raise ValueError("Expected normalized positive 512-square frame")
            noisy, disk, ring = add_speckle(image, truth, rng)
            tensor = sample["image"][None].cuda()
            score = dice(binary_logits(model(tensor), tuple(tensor.shape)), truth)
            original = capture["g"]
            binary_logits(model(torch.from_numpy(noisy)[None, None].cuda()), tuple(tensor.shape))
            perturbed = capture["g"]
            for g in (original, perturbed):
                if g.shape != (128, 128, 3) or not np.allclose(g.sum(axis=-1), 1, atol=1e-5):
                    raise ValueError("Unexpected spatial gate values")
            mask, high, low = boundary_groups(image, truth, original.shape[:2])
            roi = pool(disk, 128, 128) == 1
            control = pool(ring, 128, 128) == 1
            abs_delta = np.abs(perturbed - original)
            regions = list(zip(LABELS, (original, original, original, perturbed), (high, low, roi, roi)))
            regions.extend([("Absolute change ROI", abs_delta, roi), ("Absolute change annulus", abs_delta, control)])
            case = metrics[site, subject]
            for label, g, region in regions:
                values = g[region].mean(axis=0, dtype=np.float64)
                case[label].append(values)
                frame_rows.append(dict(site=site, subject=subject, frame=frame, region=label,
                                       n_positions=int(region.sum()), **dict(zip(BRANCHES, values))))
            case["Dice learned"].append(score)
            case["Dice uniform"].append(override_dice(model, blocks, tensor, truth, uniform_gate))
            case["Dice spatial mean"].append(override_dice(model, blocks, tensor, truth, spatial_mean_gate))
            if first_frame_maps is None:
                first_frame_maps = (original, perturbed, mask, high, low, roi)
    cases = [{k: np.mean(v, axis=0) for k, v in c.items()} for c in metrics.values()]
    means = {k: np.mean([c[k] for c in cases], axis=0).tolist() for k in cases[0]}
    penalties = np.array([c["Dice learned"] - c["Dice uniform"] for c in cases])
    spatial_delta = np.array([c["Dice learned"] - c["Dice spatial mean"] for c in cases])
    pairs = np.random.default_rng(42).integers(len(cases), size=(4000, len(cases)))
    case_rows = []
    for (site, subject), case in zip(metrics, cases):
        for label, values in case.items():
            if label.startswith("Dice"):
                case_rows.append(dict(site=site, subject=subject, region=label,
                                      Mamba="", **{"Window attention": "", "TBM": "", "Dice": float(values)}))
            else:
                case_rows.append(dict(site=site, subject=subject, region=label,
                                      **dict(zip(BRANCHES, values)), Dice=""))
    report = dict(means=means, branches=BRANCHES, n_cases=len(cases), n_frames=len(ids),
                  frames_per_case=[len(c["Dice learned"]) for c in metrics.values()],
                  epoch_one_based=24, split="test", seed=42, block="stages.0.0",
                  source_checkpoint_sha256=selection["source_checkpoint_sha256"],
                  inference_weights_sha256=weights["checkpoint_sha256"], data_splits_sha256=selection["split_sha256"],
                  source_sha256=file_sha256(__file__), samples_sha256=file_sha256(args.samples),
                  uniform_override_blocks=len(blocks), uniform_override_retraining=False,
                  paired_dice_learned_minus_uniform=dict(mean=float(penalties.mean()),
                      bootstrap_case_ci95=np.quantile(penalties[pairs].mean(axis=1), [.025, .975]).tolist(),
                      n_positive_cases=int((penalties > 0).sum())),
                  paired_dice_learned_minus_spatial_mean=dict(mean=float(spatial_delta.mean()),
                      bootstrap_case_ci95=np.quantile(spatial_delta[pairs].mean(axis=1), [.025, .975]).tolist(),
                      n_positive_cases=int((spatial_delta > 0).sum())),
                  native_boundary="Frame-specific top/bottom tertiles of absolute boundary-normal gray-level contrast, sampled +/- 1.5 gate pixels; no clinician quality labels.",
                  noise="48-input-pixel radius disk centered on the most interior plaque pixel; clipped multiplicative Gaussian speckle (SD 0.30); same ROI before/after. Control annulus 64-80 pixels.",
                  spatial_mean_override="For each frame and block, average each branch weight over H,W, then broadcast back before fusion.",
                  aggregation="Equal-weight frame means within case, then equal-weight case means.",
                  displayed_frame_policy="First sampled frame; maps cropped to plaque/ROI plus a 12-gate-pixel margin, without raw ultrasound images.")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "summary.json", report)
    write_csv(args.output / "frame_source.csv", frame_rows)
    write_csv(args.output / "case_source.csv", case_rows)
    figures(args.output, means, first_frame_maps)
    print(json.dumps(means))


if __name__ == "__main__":
    main()

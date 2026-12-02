"""Post-hoc diagnostics for legacy and explicitly reconstructed TEB blocks."""

from __future__ import annotations

from contextlib import AbstractContextManager
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion

from .evaluation import binary_logits, load_cohort, patient_key
from .model_tools import build_model, check_preprocessing, checked_device
from .results import file_sha256, write_csv, write_json


def linear_cka(x: np.ndarray, y: np.ndarray) -> float | None:
    """Centered linear CKA; rows are matching spatial observations.

    This is the biased (feature-space) estimator. Zero variance is undefined.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError("CKA needs two matrices with >=2 matching observations")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("CKA features must be finite")
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    # Rescale first to avoid overflow and preserve invariance to isotropic scale.
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx == 0 or ny == 0:
        return None
    x, y = x / nx, y / ny
    denom = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    return float(np.clip(np.linalg.norm(x.T @ y) ** 2 / denom, 0, 1)) if denom else None


class BranchCapture(AbstractContextManager):
    """Observe branch outputs without changing the forward or state_dict."""

    def __init__(self, block):
        self.block = block
        self.values = {}
        self.handles = []

    def __enter__(self):
        from src.models.TEB_Net.teb_net_reconstructed import ThreeBranchTEBBlock

        if isinstance(self.block, ThreeBranchTEBBlock):
            self.branch_names = ("mamba", "window_attention", "tbm")
            self.implementation = "three_branch_pcf"
            self.gate_granularity = "spatial_branchwise_shared_across_channels"
            modules = [("mamba", self.block.ss2d), ("window_attention", self.block.win_attn),
                       ("tbm", self.block.tbm), ("gate_weights", self.block.fusion.gate_softmax)]
        else:
            if not all(hasattr(self.block, name) for name in ("ss2d", "win_attn", "gate_proj")):
                raise ValueError("Selected module is not a supported TEB block")
            if self.block.gate_proj.in_features != 2 * self.block.gate_proj.out_features:
                raise ValueError("Expected the legacy 2C-to-C sigmoid gate")
            self.branch_names = ("mamba", "window_attention")
            self.implementation = "current_two_branch_not_manuscript_three_branch"
            self.gate_granularity = "spatial_and_channelwise_complementary_sigmoid"
            modules = [("mamba", self.block.ss2d), ("window_attention", self.block.win_attn),
                       ("gate_logits", self.block.gate_proj)]
        for key, module in modules:
            def hook(_module, _inputs, output, capture_key=key):
                self.values[capture_key] = output.detach().float().cpu()
            self.handles.append(module.register_forward_hook(hook))
        return self

    def clear(self):
        self.values.clear()

    def weights_by_branch(self) -> dict[str, np.ndarray]:
        if "gate_weights" in self.values:
            weights = self.values["gate_weights"][0].numpy()
            return {name: weights[..., i:i + 1] for i, name in enumerate(self.branch_names)}
        weights = self.values["gate_logits"][0].sigmoid().numpy()
        return {"mamba": weights, "window_attention": 1 - weights}

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.values.clear()


def diagnose_checkpoint(*, checkpoint: str, config: str, split: str, device: str,
                        output_dir: str, splits: str | None = None, block: str = "stages.0.0",
                        frames_per_patient: int = 4, positions_per_frame: int = 64,
                        seed: int = 42, site_id: str | None = None,
                        model_name: str = "teb_net") -> dict:
    if frames_per_patient < 1 or positions_per_frame < 2:
        raise ValueError("Use >=1 frames/patient and >=2 spatial positions/frame")
    target_device = checked_device(device)
    _, rows, dataset, aliases, provenance = load_cohort(config, split, splits, site_id)
    if model_name not in ("teb_net", "teb_net_reconstructed", "teb_net_legacy"):
        raise ValueError("Diagnostics support the article teb_net implementation")
    model, model_provenance = build_model(model_name, checkpoint)
    check_preprocessing(model_provenance, provenance["preprocessing"])
    model_provenance["checkpoint_preprocessing_check"] = "matched" if "checkpoint_preprocessing" in model_provenance else "unavailable_in_checkpoint"
    model.to(target_device).eval()
    core = model.model
    selected_block = core.get_submodule(block)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(patient_key(row), []).append(i)
    rng = np.random.default_rng(seed)
    output = Path(output_dir)
    cka_rows, gate_rows, samples, maps = [], [], [], []
    with BranchCapture(selected_block) as capture, torch.inference_mode():
        for key in sorted(groups):
            indices = sorted(rng.choice(groups[key], size=min(frames_per_patient, len(groups[key])), replace=False).tolist())
            features = {name: [] for name in capture.branch_names}
            site, subject = aliases[key]
            for i in indices:
                capture.clear()
                sample = dataset[i]
                binary_logits(model(sample["image"].unsqueeze(0).to(target_device)), (1, *sample["mask"].shape))
                if any(name not in capture.values for name in capture.branch_names):
                    raise ValueError("Selected block was not executed by this forward")
                m = capture.values["mamba"][0]
                gates = capture.weights_by_branch()
                if any(capture.values[name][0].shape != m.shape for name in capture.branch_names):
                    raise ValueError("Branch features must have matching HWC dimensions")
                h, w, c = m.shape
                if any(g.shape[:2] != (h, w) or not np.isfinite(g).all() for g in gates.values()) or min(h * w, positions_per_frame) < 2:
                    raise ValueError("Finite gate and >=2 feature positions required")
                positions = rng.choice(h * w, size=min(h * w, positions_per_frame), replace=False)
                for name in capture.branch_names:
                    features[name].append(capture.values[name][0].reshape(-1, c).numpy()[positions])
                truth = F.interpolate(sample["mask"].unsqueeze(0), size=(h, w), mode="nearest")[0, 0].numpy() > 0.5
                structure = np.ones((3, 3), dtype=bool)
                boundary = binary_dilation(truth, structure) & ~binary_erosion(truth, structure, border_value=0)
                regions = {"foreground_interior": truth & ~boundary, "boundary_band": boundary,
                           "background_exterior": ~truth & ~boundary}
                identity = {"site_id": site, "subject_id": subject, "frame_idx": int(rows[i]["frame_idx"])}
                for region, mask in regions.items():
                    for branch, gate in gates.items():
                        weights = gate[mask]
                        gate_rows.append({**identity, "region": region, "branch": branch,
                                          "n_positions": int(mask.sum()), "n_weights": int(weights.size),
                                          "mean": float(weights.mean()) if weights.size else None,
                                          "std": float(weights.std()) if weights.size else None})
                samples.append({**identity, "feature_shape": [h, w, c], "sampled_flat_positions": positions.tolist()})
                if len(maps) < 4:
                    gate_map = np.stack([gates[name].mean(axis=-1) for name in capture.branch_names], axis=-1)
                    maps.append((identity, gate_map, truth))
            for a, b in combinations(capture.branch_names, 2):
                score = linear_cka(np.concatenate(features[a]), np.concatenate(features[b]))
                cka_rows.append({"site_id": site, "subject_id": subject, "branch_a": a, "branch_b": b,
                                 "linear_cka": score, "n_frames": len(indices),
                                 "n_observations": sum(len(f) for f in features[a])})
    valid = [r["linear_cka"] for r in cka_rows if r["linear_cka"] is not None]
    # Average positions/channels within frame, then frames within patient;
    # subjects remain the statistical unit in group summaries.
    patient_gate = []
    for key in sorted(groups):
        site, subject = aliases[key]
        for region in ("foreground_interior", "boundary_band", "background_exterior"):
            for branch in capture.branch_names:
                vals = [r["mean"] for r in gate_rows if r["site_id"] == site and r["subject_id"] == subject
                        and r["region"] == region and r["branch"] == branch and r["mean"] is not None]
                patient_gate.append({"site_id": site, "subject_id": subject, "region": region, "branch": branch,
                                     "n_nonempty_frames": len(vals), "mean": float(np.mean(vals)) if vals else None})
    pair_scores = {}
    intervals = {}
    bootstrap = np.random.default_rng(seed)
    for a, b in combinations(capture.branch_names, 2):
        values = [r["linear_cka"] for r in cka_rows if r["branch_a"] == a and r["branch_b"] == b and r["linear_cka"] is not None]
        pair = f"{a}__{b}"
        pair_scores[pair] = float(np.mean(values)) if values else None
        intervals[pair] = (np.percentile(bootstrap.choice(values, (10000, len(values))).mean(axis=1),
                                        [2.5, 97.5]).tolist() if len(values) > 1 else None)
    report = {"implementation": capture.implementation, "branches": list(capture.branch_names),
              "gate_granularity": capture.gate_granularity,
              "provenance": {**model_provenance, **provenance, "diagnostics_source_sha256": file_sha256(__file__)}, "block": block, "seed": seed,
              "frames_per_patient": frames_per_patient, "positions_per_frame": positions_per_frame,
              "linear_cka_patient_macro": float(np.mean(valid)) if valid and len(pair_scores) == 1 else None,
              "linear_cka_patient_macro_by_pair": pair_scores,
              "linear_cka_patient_bootstrap_ci95_by_pair": intervals,
              "n_patients": len(groups), "n_cka_valid_patients": len({(r["site_id"], r["subject_id"]) for r in cka_rows if r["linear_cka"] is not None}),
              "estimator": "biased centered linear CKA; matched spatial positions; concatenate selected frames within patient",
              "boundary_definition": "GT nearest-resized to feature grid; dilation minus erosion, 3x3; post-hoc only",
              "limitations": ["These measurements describe the manuscript reconstruction" if len(capture.branch_names) == 3 else "No TBM branch",
                              "CKA does not establish necessity or clinical reliability",
                              "GT region labels do not identify blurred boundaries, noise, or artifacts"],
              "selected_samples": samples, "map_samples": [m[0] for m in maps]}
    write_csv(output / "cka_patient.csv", cka_rows)
    write_csv(output / "gate_frame_source.csv", gate_rows)
    write_csv(output / "gate_patient_source.csv", patient_gate)
    write_json(output / "diagnostics.json", report)
    from .plots import save_figure
    import matplotlib.pyplot as plt
    cka = np.eye(len(capture.branch_names))
    for i, j in combinations(range(len(capture.branch_names)), 2):
        value = pair_scores[f"{capture.branch_names[i]}__{capture.branch_names[j]}"]
        cka[i, j] = cka[j, i] = np.nan if value is None else value
    fig, ax = plt.subplots(figsize=(5, 4))
    scale = ax.imshow(cka, vmin=0, vmax=1, cmap="viridis")
    for i, j in np.ndindex(cka.shape):
        if np.isfinite(cka[i, j]):
            ax.text(j, i, f"{cka[i, j]:.2f}", color="white" if cka[i, j] < 0.5 else "black",
                    ha="center", va="center")
    ax.set_xticks(range(len(capture.branch_names)), capture.branch_names, rotation=25, ha="right")
    ax.set_yticks(range(len(capture.branch_names)), capture.branch_names)
    ax.set_title(f"Case-macro linear CKA · {block}")
    fig.colorbar(scale, ax=ax)
    save_figure(fig, output / "cka_heatmap")
    fig, axes = plt.subplots(len(maps), len(capture.branch_names) + 1, squeeze=False,
                             figsize=(3.5 * (len(capture.branch_names) + 1), 3 * len(maps)))
    for axes_row, (identity, gate_map, truth) in zip(axes, maps):
        for j, branch in enumerate(capture.branch_names):
            view = axes_row[j].imshow(gate_map[..., j], vmin=0, vmax=1, cmap="viridis")
            label = "spatial gate" if len(capture.branch_names) == 3 else "mean-channel gate"
            axes_row[j].set_title(f"{identity['subject_id']}/{identity['frame_idx']}: {branch}\n{label}")
            fig.colorbar(view, ax=axes_row[j])
        axes_row[-1].imshow(truth, vmin=0, vmax=1, cmap="gray")
        axes_row[-1].set_title("GT at feature resolution (post-hoc)")
        for axis in axes_row:
            axis.set_axis_off()
    save_figure(fig, output / "gate_maps")
    # Exact map source, with anonymous labels in diagnostics.json selected_samples.
    np.savez_compressed(output / "gate_maps_source.npz", **{f"gate_{i}": m[1] for i, m in enumerate(maps)},
                        **{f"target_{i}": m[2] for i, m in enumerate(maps)})
    return report

"""Frame-level checkpoint evaluation on a fixed, patient-disjoint cohort."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .model_tools import ROOT, build_model, check_preprocessing, checked_device
from .results import aggregate_patients, file_sha256, frame_metrics, probability_curves, probability_sha256


def patient_key(row: dict) -> tuple[str, str]:
    if "hospital" not in row or "patient_id" not in row:
        raise ValueError("Every split row must identify hospital and patient_id")
    return str(row["hospital"]), str(row["patient_id"])


def load_cohort(config_path: str | Path, split: str, splits_path: str | None = None,
                site_id: str | None = None, *, training_fit: bool = False):
    """Validate all splits; aliases are stable across models using this file."""
    from src.data.dataset import IVUSDataset, get_val_transforms

    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = Path(splits_path or config["data"]["data_splits_file"])
    if not source.is_absolute():
        source = ROOT / source
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or any(not isinstance(document.get(k), list) for k in ("train", "val", "test")):
        raise ValueError("Splits must contain train, val and test frame lists")
    previous = set()
    for label in ("train", "val", "test"):
        seen_frames = set()
        for row in document[label]:
            if type(row.get("frame_idx")) is not int or row["frame_idx"] < 0:
                raise ValueError("frame_idx must be a nonnegative integer in every split")
            identity = (*patient_key(row), row["frame_idx"])
            if identity in seen_frames:
                raise ValueError("Duplicate frames in a split")
            seen_frames.add(identity)
        keys = {patient_key(row) for row in document.get(label, [])}
        if previous & keys:
            raise ValueError("Patient overlap between splits; boosted/overlapping cohorts are not accepted")
        previous |= keys
    rows = document.get(split, [])
    allowed = ("train",) if training_fit else ("val", "test")
    if split not in allowed or not rows:
        raise ValueError(f"A nonempty split from {allowed} is required")
    identities = [(patient_key(r), int(r["frame_idx"])) for r in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate frames in the selected split")
    sites = {site: f"site_{i:02d}" for i, site in enumerate(sorted({k[0] for k in previous}), 1)}
    aliases = {key: (sites[key[0]], f"subject_{i:05d}") for i, key in enumerate(sorted(previous), 1)}
    if site_id is not None:
        rows = [row for row in rows if aliases[patient_key(row)][0] == site_id]
        if not rows:
            raise ValueError("Requested site_id has no frames in the selected split; consult audit counts")
    resolved = []
    for row in rows:
        row = dict(row)
        for field in ("image", "mask"):
            path = Path(row[field])
            if not path.is_absolute():
                path = ROOT / path
            if not path.is_file():
                raise ValueError(f"Missing processed {field} file in selected cohort")
            row[field] = str(path)
        resolved.append(row)
    dataset = IVUSDataset(resolved, transform=get_val_transforms(config), mode=split,
                          is_25d=False, preprocessing_config=config.get("preprocessing", {}))
    provenance = {"config_sha256": file_sha256(config_path), "data_splits_sha256": file_sha256(source),
                  "split": split, "preprocessing": config.get("preprocessing", {}),
                  "site_selection": site_id,
                  "evaluation_source_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in
                                               (Path(__file__), ROOT / "src/analysis/results.py", ROOT / "src/data/dataset.py")},
                  "input_mode": "2d_single_channel", "alias_policy": "sorted site/subject over entire split file; no raw identifiers exported"}
    return config, rows, dataset, aliases, provenance


def binary_logits(output, target_shape: tuple[int, ...]) -> torch.Tensor:
    if not isinstance(output, torch.Tensor) or tuple(output.shape) != target_shape:
        raise ValueError("This evaluator requires binary BCHW logits matching the target shape")
    if not torch.isfinite(output).all():
        raise ValueError("Model produced nonfinite logits")
    return output


def d4_probabilities(model, images: torch.Tensor) -> torch.Tensor:
    """Average predictions over four quarter-turns and their reflections."""
    total = torch.zeros_like(images[:, :1], dtype=torch.float32)
    for turns in range(4):
        rotated = torch.rot90(images, turns, (-2, -1))
        for reflected in (False, True):
            view = rotated.flip((-1,)) if reflected else rotated
            logits = binary_logits(model(view.contiguous()), tuple(view[:, :1].shape))
            probability = logits.sigmoid().float()
            if reflected:
                probability = probability.flip((-1,))
            total += torch.rot90(probability, -turns, (-2, -1))
    return total / 8


def evaluate_checkpoint(*, model_name: str, checkpoint: str, config: str, split: str,
                        device: str, threshold: float, splits: str | None = None,
                        pr_pixels_per_frame: int = 512, seed: int = 42,
                        internal_size: int | None = None, site_id: str | None = None,
                        result_name: str | None = None, training_fit: bool = False,
                        batch_size: int = 1, d4_tta: bool = False) -> dict:
    if not 0 < threshold < 1 or pr_pixels_per_frame < 0:
        raise ValueError("Use 0<threshold<1 and nonnegative PR sample size")
    if batch_size < 1:
        raise ValueError("Expected positive inference batch size")
    target_device = checked_device(device)
    settings, rows, dataset, aliases, provenance = load_cohort(
        config, split, splits, site_id, training_fit=training_fit,
    )
    variant = settings.get("model", {}).get("ablation_variant", "B0")
    model, model_provenance = (build_model(model_name, checkpoint, internal_size, teb_variant=variant)
                               if variant != "B0" else build_model(model_name, checkpoint, internal_size))
    check_preprocessing(model_provenance, provenance["preprocessing"])
    model_provenance["checkpoint_preprocessing_check"] = "matched" if "checkpoint_preprocessing" in model_provenance else "unavailable_in_checkpoint"
    model.to(target_device).eval()
    rng = np.random.default_rng(seed)
    frames, scores, truths = [], [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            samples = [dataset[start + index] for index in range(len(batch_rows))]
            targets = torch.stack([sample["mask"] for sample in samples])
            images = torch.stack([sample["image"] for sample in samples]).to(target_device)
            if d4_tta:
                probabilities = d4_probabilities(model, images).cpu().numpy()
            else:
                output = binary_logits(model(images), tuple(targets.shape))
                probabilities = output.sigmoid().float().cpu().numpy()
            for index, (row, target, probability) in enumerate(
                zip(batch_rows, targets.numpy()[:, 0], probabilities[:, 0]), start=start + 1,
            ):
                site, subject = aliases[patient_key(row)]
                target_hash = hashlib.sha256(np.ascontiguousarray(target, dtype=np.uint8).tobytes()).hexdigest()
                frames.append({"site_id": site, "subject_id": subject, "frame_idx": int(row["frame_idx"]),
                               "target_sha256": target_hash, "shape": list(target.shape),
                               **frame_metrics(probability, target, threshold)})
                if model_name == "teb_net":
                    frames[-1]["probability_data_sha256"] = probability_sha256(probability)
                count = probability.size if pr_pixels_per_frame == 0 else min(pr_pixels_per_frame, probability.size)
                indices = rng.choice(probability.size, size=count, replace=False)
                scores.append(probability.ravel()[indices])
                truths.append(target.ravel()[indices])
                if index % 100 == 0:
                    print(f"Evaluated {index}/{len(rows)} frames", flush=True)
    sampled_scores, sampled_truths = np.concatenate(scores), np.concatenate(truths)
    curves = probability_curves(sampled_scores, sampled_truths) if np.unique(sampled_truths).size == 2 else None
    if d4_tta:
        provenance["test_time_augmentation"] = "D4; inverse-transform each view and average 8 probabilities"
    model_result = {
        "provenance": {**model_provenance, **provenance, "prediction_source": "checkpoint_inference",
                       "inference_device": str(target_device),
                       "scan_backend": "mamba-ssm CUDA" if target_device.type == "cuda" else "PyTorch CPU reference",
                       "evaluation_scope": "training_fit" if training_fit else "held_out",
                       "threshold": threshold, "pr_sampling": {"pixels_per_frame": pr_pixels_per_frame,
                       "seed": seed, "method": "uniform_without_replacement_per_frame", "n_pixels": int(sampled_scores.size)},
                       "aggregation": "mean positive-frame metrics within patient, then patient macro mean",
                       "hd95": "symmetric pooled surface distances p95; 8-neighbor erosion; resized pixels; empty mismatch=image diagonal"},
        "per_frame": frames, "per_patient": aggregate_patients(frames), "curves": curves,
        "curves_unavailable_reason": None if curves else "Sample contains only one target class",
    }
    return {"schema_version": 1, "models": {result_name or model_name: model_result}}

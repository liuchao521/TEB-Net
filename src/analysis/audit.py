"""Read-only inventory of cohort readiness and checkpoint tensor signatures."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
import re

import torch
import yaml

from .evaluation import patient_key
from .model_tools import ROOT, software_info
from .results import file_sha256


def audit_cohort(config: str | Path, splits: str | None = None) -> dict:
    """Export counts and aliases only, without raw site or subject identifiers."""
    config = Path(config)
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    source = Path(splits or settings["data"]["data_splits_file"])
    if not source.is_absolute():
        source = ROOT / source
    document = json.loads(source.read_text(encoding="utf-8"))
    labels = ("train", "val", "test")
    if not isinstance(document, dict) or any(not isinstance(document.get(k), list) for k in labels):
        raise ValueError("Splits must contain train, val and test frame lists")
    keys = {label: {patient_key(r) for r in document[label]} for label in labels}
    all_keys = set().union(*keys.values())
    sites = {name: f"site_{i:02d}" for i, name in enumerate(sorted({k[0] for k in all_keys}), 1)}
    overlap = [{"split_a": a, "split_b": b, "n_overlapping_patients": len(keys[a] & keys[b])}
               for a, b in combinations(labels, 2)]
    counts = []
    invalid_indices = 0
    duplicate_frames = 0
    missing = {"image": 0, "mask": 0}
    for label in labels:
        seen = set()
        for row in document[label]:
            idx = row.get("frame_idx")
            if type(idx) is not int or idx < 0:
                invalid_indices += 1
            identity = (*patient_key(row), str(idx))
            duplicate_frames += int(identity in seen)
            seen.add(identity)
        for site, alias in sites.items():
            rows = [r for r in document[label] if patient_key(r)[0] == site]
            missing_here = {}
            for field in ("image", "mask"):
                unavailable = 0
                for row in rows:
                    path = Path(row[field]) if row.get(field) else None
                    if path is not None and not path.is_absolute():
                        path = ROOT / path
                    unavailable += int(path is None or not path.is_file())
                missing_here[f"missing_{field}_files"] = unavailable
                missing[field] += unavailable
            counts.append({"split": label, "site_id": alias, "n_frames": len(rows),
                           "n_patients": len({patient_key(r) for r in rows}), **missing_here})
    problems = []
    if any(row["n_overlapping_patients"] for row in overlap):
        problems.append("patient_overlap_between_splits")
    if duplicate_frames:
        problems.append("duplicate_frames_within_splits")
    if invalid_indices:
        problems.append("invalid_frame_indices")
    if any(missing.values()):
        problems.append("missing_processed_files")
    if not document["val"] or not document["test"]:
        problems.append("empty_val_or_test_split")
    return {"ready": not problems, "problems": problems, "counts_by_site": counts,
            "overlap_counts": overlap, "duplicate_frames": duplicate_frames,
            "invalid_frame_indices": invalid_indices, "missing_files": missing,
            "config_sha256": file_sha256(config), "data_splits_sha256": file_sha256(source),
            "preprocessing": settings.get("preprocessing", {}),
            "limitations": "File existence and identities only; does not read images, validate labels, or establish external-center independence"}


def inspect_checkpoint(path: str | Path) -> dict:
    """Inspect only keys/shapes; no CUDA import, model forward, or pickle fallback."""
    path = Path(path)
    report = {"file": path.name, "size_bytes": path.stat().st_size,
              "hash_status": "not_computed_inventory_only"}
    try:
        try:
            document = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except RuntimeError as exc:
            if "mmap" not in str(exc).lower():
                raise
            # Older torch archives do not support mmap; safe loading remains on.
            document = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(document, dict):
            raise ValueError("Not a checkpoint mapping")
        state = document.get("state_dict", document)
        if not isinstance(state, dict):
            raise ValueError("Not a state mapping")
        weights = {k: v for k, v in state.items() if isinstance(k, str) and isinstance(v, torch.Tensor)}
        if not weights:
            raise ValueError("No tensors found")
        names = [k.lower() for k in weights]
        gate_shapes = sorted({tuple(v.shape) for k, v in weights.items() if "gate" in k.lower() and v.ndim == 2})
        has_ss2d = any("ss2d" in k or "a_logs" in k for k in names)
        has_window = any("win_attn" in k for k in names)
        has_tbm = any(re.search(r"(^|\.)(tbm\w*|norm_tbm)(\.|$)", k) for k in names)
        two_way_gate = any(k.endswith("gate_proj.weight") and v.ndim == 2 and v.shape[1] == 2 * v.shape[0]
                           for k, v in weights.items())
        hint = "unidentified"
        if has_tbm:
            hint = "tbm_named_tensors_candidate_needs_source_verification"
        elif has_ss2d and has_window and two_way_gate:
            hint = "two_branch_hybrid_candidate_needs_strict_model_load"
        report.update({"status": "inspected", "tensor_count": len(weights),
                       "tensor_elements_including_buffers": sum(v.numel() for v in weights.values()),
                       "has_ss2d_signature": has_ss2d, "has_window_attention_signature": has_window,
                       "has_tbm_named_tensors": has_tbm, "has_2c_to_c_gate_proj": two_way_gate,
                       "gate_weight_shapes": [list(s) for s in gate_shapes], "architecture_hint": hint})
    except Exception as exc:
        # Exception messages can contain private metadata/paths; emit only type.
        report.update({"status": "unreadable_safely", "error_type": type(exc).__name__})
    return report


def audit_project(*, config: str, checkpoint_dir: str, splits: str | None = None) -> dict:
    directory = Path(checkpoint_dir)
    if not directory.is_dir():
        raise ValueError("checkpoint-dir must be an existing local directory")
    paths = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in (".pt", ".pth", ".ckpt"))
    checkpoints = []
    for i, path in enumerate(paths, 1):
        checkpoints.append(inspect_checkpoint(path))
        # Use relative path to distinguish repeated last.ckpt names. Keep local.
        checkpoints[-1]["file"] = str(path.relative_to(directory))
        print(f"Inspected checkpoint {i}/{len(paths)}", flush=True)
    return {"cohort": audit_cohort(config, splits), "checkpoints": checkpoints,
            "n_checkpoints": len(checkpoints),
            "n_tbm_named_candidates": sum(r.get("has_tbm_named_tensors", False) for r in checkpoints),
            "n_two_branch_hybrid_candidates": sum(r.get("architecture_hint", "").startswith("two_branch") for r in checkpoints),
            "software": software_info(), "audit_source_sha256": file_sha256(__file__),
            "limitations": ["Tensor names/shapes are search hints, not proof of architecture or trained status",
                            "No model inference, no weight values or raw patient IDs exported",
                            "Local inventory paths are not intended as a public data release"]}

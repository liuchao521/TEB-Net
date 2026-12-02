"""Frame-level metrics, case-level aggregation and checkpoint provenance."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


METRICS = ("dice", "iou", "precision", "recall", "specificity", "hd95")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probability_sha256(probability: np.ndarray) -> str:
    """Digest of a continuous probability image in row-major little-endian FP32."""
    return hashlib.sha256(np.ascontiguousarray(probability, dtype="<f4")).hexdigest()


def write_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def surface_hd95(prediction: np.ndarray, target: np.ndarray) -> float:
    """Symmetric surface HD95 in resized image pixels; penalize missed objects."""
    prediction, target = prediction.astype(bool), target.astype(bool)
    if prediction.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("HD95 requires matching 2D masks")
    if not prediction.any() and not target.any():
        return 0.0
    if not prediction.any() or not target.any():
        return float(np.hypot(*(np.asarray(target.shape) - 1)))
    structure = np.ones((3, 3), dtype=bool)
    pred_surface = prediction & ~binary_erosion(prediction, structure, border_value=0)
    true_surface = target & ~binary_erosion(target, structure, border_value=0)
    distances = np.concatenate([
        distance_transform_edt(~true_surface)[pred_surface],
        distance_transform_edt(~pred_surface)[true_surface],
    ])
    return float(np.percentile(distances, 95))


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict:
    if any(type(n) is not int or n < 0 for n in (tp, fp, fn, tn)):
        raise ValueError("Confusion counts must be nonnegative integers")
    if tp + fp + fn + tn == 0:
        raise ValueError("A frame must contain pixels")
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
    }


def frame_metrics(probability: np.ndarray, target: np.ndarray, threshold: float) -> dict:
    if probability.ndim != 2 or probability.shape != target.shape:
        raise ValueError("Predictions and targets must have matching 2D shapes")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Expected finite probabilities between zero and one")
    if not np.isin(target, [0, 1]).all() or not 0 < threshold < 1:
        raise ValueError("Expected binary targets and 0 < threshold < 1")
    pred, truth = probability >= threshold, target.astype(bool)
    counts = {
        "tp": int((pred & truth).sum()), "fp": int((pred & ~truth).sum()),
        "fn": int((~pred & truth).sum()), "tn": int((~pred & ~truth).sum()),
    }
    return {
        **counts, **metrics_from_counts(**counts),
        "hd95": surface_hd95(pred, truth), "positive_target": bool(truth.any()),
    }


def aggregate_patients(frames: list[dict]) -> list[dict]:
    """One row per site/subject; positive metrics average positive frames only."""
    groups: dict[tuple[str, str], list[dict]] = {}
    seen = set()
    for frame in frames:
        if not isinstance(frame.get("site_id"), str) or not isinstance(frame.get("subject_id"), str):
            raise ValueError("Frame identities must be strings")
        if type(frame.get("frame_idx")) is not int or frame["frame_idx"] < 0:
            raise ValueError("frame_idx must be a nonnegative integer")
        key = (str(frame["site_id"]), str(frame["subject_id"]))
        identity = (*key, int(frame["frame_idx"]))
        if identity in seen:
            raise ValueError("Duplicate frame identifier in evaluation results")
        seen.add(identity)
        computed = metrics_from_counts(**{k: frame[k] for k in ("tp", "fp", "fn", "tn")})
        hd95 = float(frame["hd95"])
        if not np.isfinite(hd95) or hd95 < 0:
            raise ValueError("Every frame needs a finite, nonnegative HD95")
        groups.setdefault(key, []).append({
            **frame, **computed, "hd95": hd95,
            "positive_target": frame["tp"] + frame["fn"] > 0,
        })
    if not groups:
        raise ValueError("No real frame results were supplied")
    patients = []
    for (site, subject), rows in sorted(groups.items()):
        positive = [row for row in rows if row["positive_target"]]
        empty = [row for row in rows if not row["positive_target"]]
        patients.append({
            "site_id": site, "subject_id": subject,
            "n_frames": len(rows), "n_positive": len(positive), "n_empty": len(empty),
            "dice_all_mean": float(np.mean([row["dice"] for row in rows])),
            "empty_frame_accuracy": float(np.mean([row["fp"] == 0 for row in empty])) if empty else None,
            **{
                f"{metric}_positive_mean": float(np.mean([row[metric] for row in positive])) if positive else None
                for metric in METRICS
            },
        })
    return patients


def probability_curves(scores: np.ndarray, targets: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    scores, targets = np.asarray(scores).ravel(), np.asarray(targets).ravel()
    if scores.size != targets.size or not scores.size:
        raise ValueError("PR/ROC requires paired prediction scores and targets")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Curves require finite probabilities in [0, 1]")
    if not np.isin(targets, [0, 1]).all() or np.unique(targets).size != 2:
        raise ValueError("PR/ROC requires both foreground and background pixels")
    precision, recall, thresholds = precision_recall_curve(targets, scores)
    fpr, tpr, _ = roc_curve(targets, scores)
    return {
        "precision": precision.tolist(), "recall": recall.tolist(),
        "thresholds": thresholds.tolist(),
        "average_precision": float(average_precision_score(targets, scores)),
        "fpr": fpr.tolist(), "tpr": tpr.tolist(),
        "roc_auc": float(roc_auc_score(targets, scores)), "n_pixels": int(scores.size),
    }


def load_result_bundle(paths: list[str | Path], *, training_fit: bool = False) -> dict:
    """Accept only traced evaluations; never infer observations from means."""
    merged = {"schema_version": 1, "models": {}}
    signature = None
    frame_signature = None
    for path in paths:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema_version") != 1 or not isinstance(document.get("models"), dict) or not document["models"]:
            raise ValueError("Expected schema_version=1 with real per_frame results; use the evaluate command")
        for name, model in document["models"].items():
            if name in merged["models"]:
                raise ValueError(f"Duplicate model name: {name}")
            provenance = model.get("provenance", {})
            if provenance.get("prediction_source") != "checkpoint_inference":
                raise ValueError("Only checkpoint inference results are accepted")
            for field in ("checkpoint_sha256", "data_splits_sha256", "config_sha256"):
                value = provenance.get(field, "")
                if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError(f"Missing or invalid provenance hash: {field}")
            allowed = ("train",) if training_fit else ("val", "test")
            if provenance.get("split") not in allowed or not 0 < float(provenance.get("threshold", 0)) < 1:
                raise ValueError(f"Results require a split from {allowed} and a fixed threshold")
            if training_fit and provenance.get("evaluation_scope") != "training_fit":
                raise ValueError("Training-set results must declare their evaluation scope")
            if not isinstance(provenance.get("preprocessing"), dict):
                raise ValueError("Missing preprocessing description")
            current = (provenance["data_splits_sha256"], provenance["split"], provenance["preprocessing"],
                       provenance.get("pr_sampling"), provenance.get("aggregation"), provenance.get("hd95"),
                       provenance.get("input_mode"), provenance.get("evaluation_source_sha256"))
            if signature is not None and signature != current:
                raise ValueError("Models use different splits or preprocessing; compare them separately")
            signature = current
            frames = model.get("per_frame", [])
            patients = aggregate_patients(frames)
            frames = [{**r, **metrics_from_counts(**{k: r[k] for k in ("tp", "fp", "fn", "tn")}),
                       "positive_target": r["tp"] + r["fn"] > 0} for r in frames]
            for row in frames:
                target_hash = row.get("target_sha256", "")
                shape = row.get("shape", [])
                if not isinstance(target_hash, str) or len(target_hash) != 64 or any(c not in "0123456789abcdef" for c in target_hash):
                    raise ValueError("Every frame requires target_sha256 from evaluation")
                if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape) or shape[0] * shape[1] != sum(row[k] for k in ("tp", "fp", "fn", "tn")):
                    raise ValueError("Frame shape does not match confusion counts")
            identities = sorted((r["site_id"], r["subject_id"], r["frame_idx"], r["target_sha256"], r["shape"], r["tp"] + r["fn"], r["tn"] + r["fp"]) for r in frames)
            if frame_signature is not None and identities != frame_signature:
                raise ValueError("Models must evaluate the same frames and target pixel counts")
            frame_signature = identities
            curves = model.get("curves")
            if curves is not None:
                for field in ("precision", "recall", "thresholds"):
                    if field not in curves or not np.isfinite(curves[field]).all():
                        raise ValueError("Malformed PR curve")
                precision, recall = np.asarray(curves["precision"]), np.asarray(curves["recall"])
                if precision.ndim != 1 or precision.size < 2 or precision.shape != recall.shape:
                    raise ValueError("Malformed PR curve dimensions")
                if len(curves["thresholds"]) != precision.size - 1 or np.any(np.diff(recall) > 0):
                    raise ValueError("PR recall must be nonincreasing and match thresholds")
                thresholds = np.asarray(curves["thresholds"])
                if thresholds.ndim != 1 or np.any(np.diff(thresholds) < 0) or np.any((thresholds < 0) | (thresholds > 1)):
                    raise ValueError("PR thresholds must be nondecreasing probabilities")
                if np.any((precision < 0) | (precision > 1) | (recall < 0) | (recall > 1)):
                    raise ValueError("PR values must lie in [0, 1]")
                if not np.isfinite(curves.get("average_precision", np.nan)) or not 0 <= curves["average_precision"] <= 1:
                    raise ValueError("Missing average precision")
            merged["models"][name] = {**model, "per_frame": frames, "per_patient": patients}
    if not merged["models"]:
        raise ValueError("No evaluation results")
    return merged


def summary_rows(bundle: dict, *, by_site: bool = False) -> list[dict]:
    rows = []
    for name, model in bundle["models"].items():
        groups = {None: model["per_patient"]}
        if by_site:
            groups = {}
            for patient in model["per_patient"]:
                groups.setdefault(patient["site_id"], []).append(patient)
        for site, patients in sorted(groups.items()):
            row = {"model": name, "n_patients": len(patients), "threshold": model["provenance"]["threshold"],
                   "n_positive_patients": sum(p["n_positive"] > 0 for p in patients),
                   "n_patients_with_empty_frames": sum(p["n_empty"] > 0 for p in patients),
                   "n_frames": sum(p["n_frames"] for p in patients),
                   "n_positive_frames": sum(p["n_positive"] for p in patients),
                   "n_empty_frames": sum(p["n_empty"] for p in patients)}
            if by_site:
                row["site_id"] = site
            for key in ("dice_all_mean", *(f"{m}_positive_mean" for m in METRICS), "empty_frame_accuracy"):
                values = [p[key] for p in patients if p[key] is not None]
                row[key] = float(np.mean(values)) if values else None
            # A pooled pixel AP cannot be assigned to individual centers.
            row["average_precision"] = (model.get("curves") or {}).get("average_precision") if len(patients) == len(model["per_patient"]) else None
            row["checkpoint_sha256"] = model["provenance"]["checkpoint_sha256"]
            rows.append(row)
    return rows


def write_csv(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty source-data table")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

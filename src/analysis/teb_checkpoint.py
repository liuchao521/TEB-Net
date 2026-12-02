"""Verify the FAH Figure 6/7 checkpoint against its full training-set predictions."""

import hashlib
import json
from pathlib import Path
import re
from statistics import mean

from .results import aggregate_patients, file_sha256, load_result_bundle


FAH_SPLIT_SHA256 = "7d4e31d5e7bef70e239e0800bfc6db33e3973ce89397b5025cfc859149e94579"
TARGET_TRAIN_DICE = "0.7568"
# SHA-256 of sorted (anonymous site, subject, frame index, binary reference-mask hash).
# These signatures identify the original FAH cohorts independently of model predictions.
FRAME_SIGNATURES = {
    "train": "1b59e9be69792e6482774c558e94e6dee477d6f4cf4f97c0b89614dc5436ba24",
    "test": "583682006de15138e0fc80c839db82f59cb3a6cfba97c22734cff7f59ffd594f",
}


def is_teb_name(name: str) -> bool:
    return re.sub(r"[^a-z0-9]", "", name.lower()).startswith("tebnet")


def teb_records(models: dict) -> list[dict]:
    records = []
    for label, model in models.items():
        meta = model["provenance"]
        names = (label, meta.get("model_name", ""))
        if any(is_teb_name(n) for n in names) or meta.get("reconstruction_id") == "teb_manuscript_pcf_urm_cd_rd_v2":
            records.append(model)
    return records


def single_teb(models: dict) -> dict:
    records = teb_records(models)
    if len(records) != 1:
        raise ValueError("Expected one TEB-Net record in the supplied evaluation")
    return records[0]


def read_teb_archive(path: Path, split: str) -> dict:
    bundle = load_result_bundle([path], training_fit=split == "train")
    return single_teb(bundle["models"])


def verify_prediction(model: dict, split: str, digest: str) -> None:
    meta = model["provenance"]
    expected = {"model_name": "teb_net", "prediction_source": "checkpoint_inference",
                "checkpoint_sha256": digest, "data_splits_sha256": FAH_SPLIT_SHA256,
                "split": split, "threshold": 0.5, "ablation_variant": "B0",
                "reconstruction_id": "teb_manuscript_pcf_urm_cd_rd_v2"}
    if split == "train":
        expected["evaluation_scope"] = "training_fit"
    for field, value in expected.items():
        if meta.get(field) != value:
            raise ValueError(f"TEB-Net {split} evaluation has a different {field}")
    if meta.get("test_time_augmentation"):
        raise ValueError("Expected single-view FAH predictions")
    frames = sorted((r["site_id"], r["subject_id"], r["frame_idx"], r["target_sha256"])
                    for r in model["per_frame"])
    signature = hashlib.sha256(json.dumps(frames, separators=(",", ":")).encode()).hexdigest()
    if signature != FRAME_SIGNATURES[split]:
        raise ValueError(f"TEB-Net {split} frame identities or masks differ from the complete FAH split")


def training_proof(checkpoint: Path, train_model: dict) -> dict:
    digest = file_sha256(checkpoint)
    verify_prediction(train_model, "train", digest)
    patients = aggregate_patients(train_model["per_frame"])
    # aggregate_patients recalculates Dice from TP/FP/FN for every frame.
    score = mean(p["dice_positive_mean"] for p in patients)
    if f"{score:.4f}" != TARGET_TRAIN_DICE:
        raise ValueError(f"TEB-Net {digest[:12]}: measured FAH training case-macro Dice "
                         f"{score:.8f}; required {TARGET_TRAIN_DICE} to four decimal places")
    return {"checkpoint_sha256": digest, "data_splits_sha256": FAH_SPLIT_SHA256,
            "measured_train_case_macro_dice": score, "required_rounded_dice": TARGET_TRAIN_DICE,
            "threshold": 0.5, "cases": len(patients), "frames": len(train_model["per_frame"])}

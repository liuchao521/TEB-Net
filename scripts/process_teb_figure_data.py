"""图 6、图 7 的 CPU 数据处理入口。输入为逐帧概率图与掩膜，或项目的评估 JSON。"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.plots import export_bundle
from src.analysis.results import (
    aggregate_patients, file_sha256, frame_metrics, load_result_bundle, probability_curves, probability_sha256,
)
from src.analysis.teb_checkpoint import (
    is_teb_name, read_teb_archive, single_teb, teb_records, training_proof, verify_prediction,
)

THRESHOLD = 0.5
PR_PIXELS = 512
SEED = 42
ID_COLUMNS = {"split", "site_id", "subject_id", "frame_idx", "mask"}


def read_manifest(path: Path, split: str) -> tuple[list[dict], dict[str, str]]:
    """CSV 保留划分文件的帧序；每个 prob_ 列是一种模型在同一帧上的预测。"""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not ID_COLUMNS.issubset(fields):
            raise ValueError(f"CSV must have unique headers including {sorted(ID_COLUMNS)}")
        models = {key[5:]: key for key in fields if key.startswith("prob_")}
        if not models or "" in models:
            raise ValueError("Supply at least one named probability column, e.g. prob_TEB-Net")
        rows = []
        cases = {}
        frames = set()
        for row in reader:
            site, subject, group = row["site_id"], row["subject_id"], row["split"]
            if not site or not subject or group not in {"train", "val", "test"}:
                raise ValueError(f"Invalid case or split on CSV line {reader.line_num}")
            case = (site, subject)
            if cases.setdefault(case, group) != group:
                raise ValueError(f"A case occurs in different splits on CSV line {reader.line_num}")
            index = int(row["frame_idx"])
            key = (site, subject, index)
            if index < 0 or key in frames:
                raise ValueError(f"Invalid or duplicate frame on CSV line {reader.line_num}")
            frames.add(key)
            if group == split:
                if not all(row.get(k) for k in ("mask", *models.values())):
                    raise ValueError(f"Missing mask or prediction on CSV line {reader.line_num}")
                row["frame_idx"] = index
                rows.append(row)
    if not rows or len({row["site_id"] for row in rows}) != 1:
        raise ValueError("Expected positive FAH frames from one site in the requested split")
    return rows, models


def process_maps(path: Path, split: str) -> dict:
    rows, columns = read_manifest(path, split)
    rng = np.random.default_rng(SEED)
    frames = {name: [] for name in columns}
    scores = {name: [] for name in columns}
    targets = []

    for row in rows:
        target = np.load(path.parent / row["mask"], allow_pickle=False)
        if target.ndim != 2 or not np.isin(target, (0, 1)).all() or not target.any():
            raise ValueError("This positive-frame protocol requires a nonempty 2D binary plaque mask")
        target = np.ascontiguousarray(target, dtype=np.uint8)
        identity = {key: row[key] for key in ("site_id", "subject_id", "frame_idx")}
        identity.update(shape=list(target.shape), target_sha256=hashlib.sha256(target).hexdigest())

        # 图 7B 每帧只抽取一次坐标。所有模型使用相同像素，随机数生成器跨帧连续使用。
        indices = rng.choice(target.size, size=min(PR_PIXELS, target.size), replace=False)
        targets.append(target.ravel()[indices])
        for name, column in columns.items():
            source = path.parent / row[column]
            probability = np.load(source, allow_pickle=False)
            if not np.issubdtype(probability.dtype, np.floating):
                raise ValueError(f"Expected floating-point probabilities in {column}")
            # 图 6、7A 用整帧像素计算 TP/FP/FN/TN，随后由计数得到 Dice 等指标。
            # frame_metrics 同时检查两张图的尺寸、概率范围和有限性。
            if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
                raise ValueError(f"Invalid probability in {source.name}")
            probability = probability.astype(np.float32, copy=False) if is_teb_name(name) else probability
            metrics = frame_metrics(probability, target, THRESHOLD)
            record = {**identity, **metrics, "probability_file_sha256": file_sha256(source)}
            if is_teb_name(name):
                record["probability_data_sha256"] = probability_sha256(probability)
            frames[name].append(record)
            scores[name].append(probability.ravel()[indices])

    sampled_targets = np.concatenate(targets)
    models = {}
    for name in columns:
        # 每位患者先对本人的阳性帧取算术平均；绘图导出时，再对患者等权平均。
        patients = aggregate_patients(frames[name])
        # PR 和 AP 从连续概率计算。全阈值 PR 坐标与阈值 0.5 的雷达指标分别保存。
        curve = probability_curves(np.concatenate(scores[name]), sampled_targets)
        models[name] = {
            "per_frame": frames[name], "per_patient": patients, "curves": curve,
            "provenance": {
                "prediction_source": "supplied_probability_maps", "split": split,
                "evaluation_scope": "training_fit" if split == "train" else "held_out",
                "threshold": THRESHOLD, "checkpoint_sha256": None,
                "pr_sampling": {"pixels_per_frame": PR_PIXELS, "seed": SEED,
                                "method": "uniform_without_replacement_per_frame",
                                "n_pixels": int(sampled_targets.size)},
            },
        }
    return {"schema_version": 1, "models": models}


def process_archives(paths: list[Path], split: str) -> dict:
    # 存档含整帧混淆计数及已计算的 PR 坐标。由计数重算所有患者分数，
    # 并用 PR 阶梯面积核对 AP；只有概率图输入模式会重新进行像素抽样。
    bundle = load_result_bundle(paths, training_fit=(split == "train"))
    reference_order = None
    for name, model in bundle["models"].items():
        meta = model["provenance"]
        sampling = meta.get("pr_sampling", {})
        rows = model["per_frame"]
        if meta["split"] != split or meta["threshold"] != THRESHOLD:
            raise ValueError(f"{name}: split or segmentation threshold does not match")
        if len({r["site_id"] for r in rows}) != 1 or not all(r["positive_target"] for r in rows):
            raise ValueError(f"{name}: expected one site and positive frames only")
        order = [(r["site_id"], r["subject_id"], r["frame_idx"]) for r in rows]
        if reference_order is not None and order != reference_order:
            raise ValueError(f"{name}: frame order differs across archives for pixel sampling")
        reference_order = order
        curve = model.get("curves")
        n_pixels = sum(min(PR_PIXELS, r["shape"][0] * r["shape"][1]) for r in rows)
        if (not curve or sampling.get("seed") != SEED or sampling.get("pixels_per_frame") != PR_PIXELS
                or sampling.get("method") != "uniform_without_replacement_per_frame"
                or sampling.get("n_pixels") != n_pixels or curve.get("n_pixels") != n_pixels):
            raise ValueError(f"{name}: missing or incompatible pixel PR sampling record")
        ap = -np.sum(np.diff(curve["recall"]) * np.asarray(curve["precision"][:-1]))
        if not np.isclose(ap, curve["average_precision"], atol=1e-10, rtol=1e-10):
            raise ValueError(f"{name}: archived AP disagrees with its PR coordinates")
    return bundle


def verify_teb_inputs(args, bundle: dict) -> list[Path]:
    models = teb_records(bundle["models"])
    if not models:
        if args.teb_checkpoint or args.teb_train_evaluation or args.teb_evaluation:
            raise ValueError("TEB-Net inputs were supplied but no TEB-Net record was found")
        return []
    if args.teb_checkpoint is None:
        raise ValueError("A figure containing TEB-Net requires --teb-checkpoint")
    extra = [args.teb_checkpoint]
    if args.teb_train_evaluation:
        train = read_teb_archive(args.teb_train_evaluation, "train")
        extra.append(args.teb_train_evaluation)
    elif args.split == "train" and args.evaluation:
        train = single_teb(bundle["models"])
    else:
        raise ValueError("Supply --teb-train-evaluation for this checkpoint")
    proof = training_proof(args.teb_checkpoint, train)
    for model in models:
        reference = model
        if args.maps:
            if args.split == "train":
                reference = train
            elif args.teb_evaluation:
                reference = read_teb_archive(args.teb_evaluation, args.split)
                extra.append(args.teb_evaluation)
            else:
                raise ValueError("TEB-Net test maps require --teb-evaluation for that test split")
        verify_prediction(reference, args.split, proof["checkpoint_sha256"])
        if args.maps:
            keys = ("site_id", "subject_id", "frame_idx", "target_sha256", "probability_data_sha256")
            expected = [tuple(r.get(k) for k in keys) for r in reference["per_frame"]]
            supplied = [tuple(r.get(k) for k in keys) for r in model["per_frame"]]
            if any(row[-1] is None for row in expected):
                raise ValueError("Archive lacks probability hashes; use --evaluation or export fresh inference")
            if expected != supplied:
                raise ValueError("TEB-Net probability maps, masks or frame order differ from checkpoint inference")
            model["provenance"]["checkpoint_sha256"] = proof["checkpoint_sha256"]
        elif args.split == "train" and reference is not train:
            training_proof(args.teb_checkpoint, reference)
        model["provenance"]["training_dice_check"] = proof
    return extra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--maps", type=Path, help="CSV listing paired .npy probability maps and masks")
    inputs.add_argument("--evaluation", nargs="+", type=Path, help="One or more matched evaluation JSONs")
    parser.add_argument("--verify-manuscript", action="store_true", help="Apply the original full FAH training provenance checks")
    parser.add_argument("--teb-checkpoint", type=Path, help="TEB-Net weights whose full FAH train Dice rounds to 0.7568")
    parser.add_argument("--teb-train-evaluation", type=Path, help="Full training-fit inference JSON for those weights")
    parser.add_argument("--teb-evaluation", type=Path, help="Matching test inference JSON for TEB-Net test probability maps")
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}")
    if args.maps:
        paths = [args.maps]
        bundle = process_maps(args.maps, args.split)
    else:
        paths = args.evaluation
        bundle = process_archives(paths, args.split)

    try:
        if args.verify_manuscript or args.teb_checkpoint or args.teb_train_evaluation or args.teb_evaluation:
            paths = [*paths, *verify_teb_inputs(args, bundle)]
        for record in bundle["models"].values():
            record["provenance"]["manuscript_checkpoint_verified"] = "training_dice_check" in record["provenance"]
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "figures"
        export_bundle(bundle, paths, staged, paper_layout=True)
        staged.rename(out)
    print(f"Saved frame, patient, summary and PR tables and Figures 6/7 to {out}")


if __name__ == "__main__":
    main()

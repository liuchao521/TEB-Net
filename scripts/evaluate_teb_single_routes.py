"""Measure each PCF route with a frozen full-model checkpoint on a held-out cohort."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis.evaluation import binary_logits, load_cohort, patient_key
from src.analysis.model_tools import build_model, check_preprocessing
from src.analysis.results import METRICS, aggregate_patients, file_sha256, frame_metrics, write_csv, write_json


def force_route(index):
    def one_hot(_module, _inputs, weights):
        selected = torch.zeros_like(weights)
        selected[..., index] = 1
        return selected

    return one_hot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "splits", "checkpoint", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    _, rows, dataset, aliases, cohort = load_cohort(args.config, "test", str(args.splits))
    model, weights = build_model("teb_net", str(args.checkpoint))
    model.cuda().eval()
    check_preprocessing(weights, cohort["preprocessing"])
    blocks = [block for stage in model.model.stages for block in stage]
    full, = json.loads(args.reference.read_bytes())["models"].values()
    ref = full["provenance"]
    for field, expected in {
        "checkpoint_sha256": weights["checkpoint_sha256"], "data_splits_sha256": cohort["data_splits_sha256"],
        "config_sha256": cohort["config_sha256"], "source_sha256": weights["source_sha256"],
        "threshold": 0.5, "split": "test", "internal_size": [512, 512],
    }.items():
        if ref[field] != expected:
            raise ValueError(f"Full-model reference mismatch: {field}")
    if len(full["per_frame"]) != len(rows) or args.batch_size < 1:
        raise ValueError("Invalid batch size or frame pairing")
    threshold = ref["threshold"]
    sampling = ref["pr_sampling"]
    if sampling["method"] != "uniform_without_replacement_per_frame":
        raise ValueError("Unsupported reference pixel sampling")
    cases, summary = [], []
    frames = []

    def record(label, frame_rows, auc, ap):
        patients = aggregate_patients(frame_rows)
        for item in patients:
            if item["n_positive"] != item["n_frames"]:
                raise ValueError("Expected the positive-frame evaluation cohort")
        cases.extend(dict(route=label, **p) for p in patients)
        frames.extend(dict(route=label, **f) for f in frame_rows)
        summary.append(dict(route=label, cases=len(patients), frames=len(frame_rows),
                            **{m: float(np.mean([p[m + "_positive_mean"] for p in patients]))
                               for m in METRICS}, auc=auc, ap=ap))

    record("full", full["per_frame"], full["curves"]["roc_auc"], full["curves"]["average_precision"])
    for route_index, label in enumerate(("global_SS2D", "local_window", "boundary_TBM")):
        rng = np.random.default_rng(sampling["seed"])
        observations, scores, truths = [], [], []
        with torch.inference_mode(), ExitStack() as stack:
            for block in blocks:
                stack.enter_context(block.fusion.gate_softmax.register_forward_hook(force_route(route_index)))
            for start in range(0, len(rows), args.batch_size):
                samples = [dataset[i] for i in range(start, min(start + args.batch_size, len(rows)))]
                targets = torch.stack([item["mask"] for item in samples])
                images = torch.stack([item["image"] for item in samples]).cuda()
                probs = binary_logits(model(images), tuple(targets.shape)).sigmoid().cpu().numpy()[:, 0]
                for i, (prob, target) in enumerate(zip(probs, targets.numpy()[:, 0]), start):
                    row = rows[i]
                    site, subject = aliases[patient_key(row)]
                    digest = hashlib.sha256(np.ascontiguousarray(target, dtype=np.uint8).tobytes()).hexdigest()
                    identity = dict(site_id=site, subject_id=subject, frame_idx=int(row["frame_idx"]),
                                    shape=list(target.shape), target_sha256=digest)
                    if any(full["per_frame"][i][k] != v for k, v in identity.items()):
                        raise ValueError("Frame order or segmentation target differs from reference")
                    observations.append({**identity, **frame_metrics(prob, target, threshold)})
                    ids = rng.choice(prob.size, size=min(prob.size, sampling["pixels_per_frame"]), replace=False)
                    scores.append(prob.ravel()[ids])
                    truths.append(target.ravel()[ids])
                if (start + len(samples)) % 100 == 0:
                    print(f"{label}: {start + len(samples)}/{len(rows)}", flush=True)
        y, s = np.concatenate(truths), np.concatenate(scores)
        if len(y) != sampling["n_pixels"]:
            raise ValueError("Pixel sampling size differs from the full model")
        record(label, observations, float(roc_auc_score(y, s)), float(average_precision_score(y, s)))
        print(label, summary[-1], flush=True)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "case_source.csv", cases)
    write_csv(args.output / "frame_source.csv", frames)
    write_json(args.output / "provenance.json", {
        **weights, **cohort, "reference_sha256": file_sha256(args.reference),
        "analysis_sha256": file_sha256(__file__), "batch_size": args.batch_size,
        "pcf_blocks": len(blocks), "analysis": "one-hot replacement after softmax in every PCF block, frozen B0",
        "full_row": "archived checkpoint inference on identical frame identities and target hashes",
        "threshold": threshold, "pr_sampling": sampling, "aggregation": ref["aggregation"],
        "hd95": ref["hd95"], "device": torch.cuda.get_device_name(), "autocast": False,
    })


if __name__ == "__main__":
    main()

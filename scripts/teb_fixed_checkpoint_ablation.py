"""Evaluate paired inference-time interventions on a saved TEB-Net B0 checkpoint."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.evaluation import binary_logits, load_cohort, patient_key
from src.analysis.model_tools import build_model, check_preprocessing
from src.analysis.results import aggregate_patients, file_sha256, frame_metrics, write_csv, write_json

SUBSETS = {
    "without_ss2d": (1, 2), "without_window": (0, 2), "without_tbm": (0, 1),
    "only_ss2d": (0,), "only_window": (1,), "only_tbm": (2,),
}
CONDITIONS = ("original", "global_attention", "equal", *SUBSETS, "without_difference", "without_urm")
ID_FIELDS = ("site_id", "subject_id", "frame_idx")


def fuse(module, parts, condition):
    if condition == "equal":
        return module.drop_path(sum(parts) / len(parts))
    active = SUBSETS.get(condition, (0, 1, 2))
    if len(active) == 1:
        return module.drop_path(parts[active[0]])
    if condition == "global_attention":
        context = [part.mean(dim=(1, 2), keepdim=True) for part in parts]
    else:
        # A disabled branch also loses its path into the gate predictor.
        context = [part if i in active else torch.zeros_like(part) for i, part in enumerate(parts)]
    logits = module.gate_mlp(torch.cat(context, dim=-1))[..., list(active)]
    weights = logits.float().softmax(dim=-1).to(parts[0].dtype)
    return module.drop_path(sum(weights[..., j:j+1] * parts[i] for j, i in enumerate(active)))


@contextmanager
def override_forward(module, forward):
    """Apply one inference intervention and restore the module on exit."""
    has_override = "forward" in vars(module)
    previous = vars(module).get("forward")
    module.forward = forward
    try:
        yield
    finally:
        if has_override:
            module.forward = previous
        else:
            del module.forward


@contextmanager
def intervene(model, condition):
    with ExitStack() as stack:
        if condition == "without_urm":
            for urm in model.urm_modules:
                stack.enter_context(override_forward(urm, lambda x: x))
        elif condition != "original":
            for stage in model.stages:
                for block in stage:
                    if condition == "without_difference":
                        # T = Z + central(Z) * radial(Z) becomes T = Z.
                        stack.enter_context(override_forward(block.tbm, lambda z: z))
                    else:
                        module = block.fusion
                        def replacement(*parts, module=module):
                            return fuse(module, parts, condition)
                        stack.enter_context(override_forward(module, replacement))
        yield


def identity(row):
    return tuple(row[k] for k in ID_FIELDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "samples", "reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.samples.read_text())
    _, rows, dataset, aliases, data = load_cohort(args.config, "test")
    model, weights = build_model("teb_net", str(args.checkpoint))
    check_preprocessing(weights, data["preprocessing"])
    reference = next(iter(json.loads(args.reference.read_text())["models"].values()))
    for field, key in (("source_checkpoint_sha256", "checkpoint_sha256"), ("split_sha256", "data_splits_sha256")):
        observed = {**weights, **data}[key]
        if observed != manifest[field] or observed != reference["provenance"][key]:
            raise ValueError(f"Source mismatch: {key}")
    ref_prov = reference["provenance"]
    if ref_prov["split"] != "test" or ref_prov["threshold"] != 0.5:
        raise ValueError("Expected a held-out test reference with threshold 0.5")
    indices = {(*aliases[patient_key(row)], row["frame_idx"]): i for i, row in enumerate(rows)}
    order = [identity(row) for row in manifest["samples"]]
    if len(set(order)) != len(order) or not order:
        raise ValueError("Sample identities must be unique and nonempty")
    samples = [dataset[indices[key]] for key in order]
    prior = {identity(row): row for row in reference["per_frame"]}
    for key, sample in zip(order, samples):
        mask = sample["mask"][0].numpy()
        if not mask.any() or hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8)).hexdigest() != prior[key]["target_sha256"]:
            raise ValueError("Mask disagrees with the positive-frame reference")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.cuda().eval()
    frames, patients, summary = [], [], []
    with torch.inference_mode():
        for condition in CONDITIONS:
            measured = []
            with intervene(model.model, condition):
                for key, sample in zip(order, samples):
                    image = sample["image"].unsqueeze(0).cuda()
                    logits = binary_logits(model(image), tuple(image.shape))
                    probability = logits.sigmoid()[0, 0].cpu().numpy()
                    score = frame_metrics(probability, sample["mask"][0].numpy(), 0.5)
                    measured.append(dict(zip(ID_FIELDS, key), **score))
            if condition == "original":
                max_diff = max(abs(r["dice"] - prior[identity(r)]["dice"]) for r in measured)
                if max_diff > 0.001:
                    raise ValueError(f"Baseline differs from archived per-frame Dice by {max_diff}")
            per_case = sorted(aggregate_patients(measured), key=lambda r: (r["site_id"], r["subject_id"]))
            scores = np.array([row["dice_positive_mean"] for row in per_case])
            if condition == "original":
                baseline = scores.copy()
                draws = np.random.default_rng(42).integers(len(scores), size=(10000, len(scores)))
            delta = scores - baseline
            low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            summary.append({"condition": condition, "cases": len(scores), "frames": len(measured),
                            "dice": float(scores.mean()), "paired_delta": float(delta.mean()),
                            "ci_low": float(low), "ci_high": float(high),
                            "recall": float(np.mean([r["recall_positive_mean"] for r in per_case])),
                            "hd95_px": float(np.mean([r["hd95_positive_mean"] for r in per_case]))})
            frames.extend(dict(condition=condition, **r) for r in measured)
            patients.extend(dict(condition=condition, **r) for r in per_case)
            print(f"{condition}: Dice={scores.mean():.6f}", flush=True)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "patients.csv", patients)
    write_csv(args.output / "frames.csv", frames)
    write_json(args.output / "provenance.json", {
        **weights, **data, "intervention": "frozen B0; all encoder blocks or all three URM skips",
        "reference_sha256": file_sha256(args.reference), "sample_manifest_sha256": file_sha256(args.samples),
        "max_frame_dice_error_vs_reference": max_diff, "fp32": True, "threshold": 0.5,
        "batch_size": 1, "gpu": torch.cuda.get_device_name(), "bootstrap": "paired cases, 10000, percentile, seed 42",
        "source_sha256_intervention": file_sha256(__file__), "sample_ids": manifest["samples"],
    })


if __name__ == "__main__":
    main()

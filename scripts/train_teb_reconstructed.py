"""Seeded training entry for the explicitly reconstructed TEB-Net version."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--run-tag", default="manuscript_v2")
    parser.add_argument("--masked-pretrained", type=Path,
                        help="Initialize from matching masked reconstruction weights")
    parser.add_argument("--check-only", action="store_true", help="Check cohort/config only; no training or model forward")
    parser.add_argument("--check-batches", action="store_true", help="Run up to two training and validation batches, including DDP if configured")
    args = parser.parse_args(argv)
    import torch
    import yaml
    from src.analysis.audit import audit_cohort
    from src.models.TEB_Net.teb_net_reconstructed import TEBNetReconstructed, ablation_options

    try:
        settings = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        model_settings = settings.get("model", {})
        if (model_settings.get("name") != "teb_net" or
                model_settings.get("reconstruction_id") != TEBNetReconstructed.reconstruction_id):
            raise ValueError("Config must declare this reconstructed model and its reconstruction_id")
        internal_size = model_settings.get("internal_size", 512)
        use_cpu = settings["hardware"].get("accelerator") == "cpu"
        if internal_size != (64 if use_cpu else 512):
            raise ValueError("Use internal_size 64 for the CPU training configuration or 512 for the manuscript GPU config")
        variant = model_settings.get('ablation_variant', 'B0')
        ablation_options(variant)
        loss_settings = settings.get('loss', {})
        if (loss_settings.get('name') in ('focal_tversky', 'focaltversky',
                                          'teb_ft_boundary', 'teb_ft_hd') and
                loss_settings.get('focal_tversky_exponent') != 'inverse_gamma'):
            raise ValueError('Manuscript Eq. (15) requires focal_tversky_exponent=inverse_gamma')
        cohort = audit_cohort(args.config)
        if not cohort["ready"]:
            raise ValueError(f"Cohort check failed: {', '.join(cohort['problems'])}")
        if args.masked_pretrained and not args.masked_pretrained.is_file():
            raise ValueError("Masked reconstruction checkpoint is missing")
        if args.check_only:
            print(json.dumps({"model_name": "teb_net",
                              "reconstruction_id": TEBNetReconstructed.reconstruction_id,
                              "cohort_ready": True, "counts_by_site": cohort["counts_by_site"],
                              "internal_size": internal_size, "ablation_variant": variant,
                              "config_sha256": cohort["config_sha256"],
                              "data_splits_sha256": cohort["data_splits_sha256"],
                              "cuda_available": torch.cuda.is_available(), "training_started": False}, indent=2))
            return 0
        if not use_cpu and not torch.cuda.is_available():
            raise ValueError("Use configs/train_cpu.yaml on CPU or install the listed CUDA dependencies on an NVIDIA host")
        required = int(settings["hardware"].get("gpus", 1))
        if not use_cpu and required > torch.cuda.device_count():
            raise ValueError(f"Config requests {required} GPUs, only {torch.cuda.device_count()} are visible")
        if settings["training"].get("warmup_epochs", 0):
            raise ValueError("The shared trainer applies plain cosine without warmup; declare warmup_epochs=0")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_tag):
            raise ValueError("run-tag must contain only letters, numbers, underscores or hyphens")
        run_tag = args.run_tag + ("_batch_check" if args.check_batches else "")
        checkpoint_dir = ROOT / "checkpoints" / f"teb_net_{run_tag}"
        if checkpoint_dir.exists() and any(checkpoint_dir.rglob("*.ckpt")):
            raise ValueError("This run-tag already contains checkpoints; choose a new run-tag to keep experiments separate")
        if int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0:
            from src.analysis.model_tools import software_info, SS2D_SOURCE
            from src.analysis.results import file_sha256, write_json
            from src.utils.metrics import use_expensive_validation_metrics

            sources = [ROOT / name for name in (
                "src/models/TEB_Net/teb_net_reconstructed.py", "src/models/TEB_Net/teb_net.py",
                "src/models/segmentation_factory.py", "src/models/ss2d.py",
                "src/data/dataset.py", "src/data/sampler.py", "src/data/teb_cohort.py",
                "src/utils/metrics.py", "train_segmentation_model.py",
                "scripts/train_teb.py", "scripts/train_teb_reconstructed.py")]
            sources.append(SS2D_SOURCE)
            write_json(ROOT / "logs/teb_runs" / run_tag / "manifest.json", {
                "model_name": "teb_net", "reconstruction_id": TEBNetReconstructed.reconstruction_id,
                "config": settings, "config_sha256": cohort["config_sha256"],
                "data_splits_sha256": cohort["data_splits_sha256"],
                "counts_by_site": cohort["counts_by_site"], "software": software_info(),
                "source_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted(set(sources))},
                "check_batches": args.check_batches, "declared_seed": int(settings["data"].get("seed", 42)),
                "scheduler": "epoch-wise cosine, eta_min=1e-6, no warmup",
                "compute_expensive_validation": use_expensive_validation_metrics(settings),
                "batch_size_per_gpu": settings["training"]["batch_size"], "requested_gpus": required,
                "masked_pretrained_sha256": file_sha256(args.masked_pretrained) if args.masked_pretrained else None})
        from pytorch_lightning import seed_everything
        from train_segmentation_model import main as train_main

        seed_everything(int(settings["data"].get("seed", 42)), workers=True)
        original_args = sys.argv
        # Lightning's DDP launcher re-executes sys.argv[0]. Children must run
        # the generic trainer, whose parser accepts these forwarded arguments.
        sys.argv = [str(ROOT / "train_segmentation_model.py"), "--model_name", "teb_net",
                    "--config", args.config, "--run_tag", run_tag]
        if args.check_batches:
            sys.argv.append("--check-batches")
        if args.masked_pretrained:
            sys.argv.extend(("--masked-pretrained", str(args.masked_pretrained.resolve())))
        try:
            train_main()
        finally:
            sys.argv = original_args
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(2, f"Reconstructed training failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

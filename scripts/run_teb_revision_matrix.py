"""Train and evaluate the 24 configurations from the v2 reviewer response."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import re
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARCHITECTURE = (
    "B1", "B2", "B3", "B4", "B5", "B6", "F1", "F2", "F3", "F4",
    "T1", "U1", "U2", "U3", "U4", "U5",
)
LOSS_CHANGES = {
    "L1": {"name": "teb_bce_dice", "bce_weight": 0.5, "dice_weight": 0.5},
    "L2": {"name": "teb_ft_boundary", "auxiliary_weight": 0.1, "boundary_boost": 3.0},
    "L3": {"name": "teb_ft_hd", "auxiliary_weight": 0.1, "distance_scale_pixels": 32.0},
    "S1": {"tversky_alpha": 0.2, "tversky_beta": 0.8},
    "S2": {"tversky_alpha": 0.4, "tversky_beta": 0.6},
    "S3": {"focal_tversky_gamma": 1.0},
    "S4": {"focal_tversky_gamma": 2.0},
}
SETTINGS = ("B0", *ARCHITECTURE, *LOSS_CHANGES)


def write_configs(base_path: Path, directory: Path) -> dict[str, Path]:
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"B0": base_path}
    for setting in SETTINGS[1:]:
        config = deepcopy(base)
        if setting in ARCHITECTURE:
            config["model"]["ablation_variant"] = setting
        config["loss"].update(LOSS_CHANGES.get(setting, {}))
        config["experiment_name"] = f"{base['experiment_name']}_{setting}"
        path = directory / f"{setting}.yaml"
        source = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
        if path.exists() and path.read_text(encoding="utf-8") != source:
            raise ValueError(f"Stored configuration differs: {path}")
        path.write_text(source, encoding="utf-8")
        paths[setting] = path
    return paths


def run(script: str, args: list[str], *, log: Path, failures: list[str]) -> bool:
    print(f"{script} -> {log}", flush=True)
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.run([sys.executable, "-u", f"scripts/{script}", *args],
                                 cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if process.returncode:
        message = f"{log} exited with status {process.returncode}"
        print(message, flush=True)
        failures.append(message)
    return process.returncode == 0


def best_checkpoint(log: Path, tag: str) -> Path:
    with log.open(encoding="utf-8") as handle:
        candidates = [line.strip().split("最佳模型:", 1)[1].strip()
                      for line in handle if "训练完成！最佳模型:" in line]
    directory = (ROOT / "checkpoints" / f"teb_net_{tag}").resolve()
    for candidate in reversed(candidates):
        path = (ROOT / candidate).resolve()
        if path.parent == directory and path.is_file():
            return path
    raise ValueError(f"Training log did not report an existing best checkpoint: {log}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("configs/base_config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("logs/teb_revision/matrix_v2_v100_s42"))
    parser.add_argument("--settings", nargs="+", choices=SETTINGS, default=SETTINGS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--b0-log", type=Path, help="Successful existing B0 training log")
    parser.add_argument("--b0-tag", default="b0_multicenter_v2_v100_s42")
    parser.add_argument("--external-splits", default="data_processed/teb_multicenter_v1/data_splits_external.json",
                        help="External evaluation split matching the base training cohort")
    parser.add_argument("--internal-only", action="store_true",
                        help="Evaluate only the internal test split")
    parser.add_argument("--skip-diagnostics", action="store_true",
                        help="Only train, evaluate, and export comparison tables")
    parser.add_argument("--run-tag-prefix", default="v2_v100_s42",
                        help="Run tag prefix shared by the non-B0 settings")
    parser.add_argument("--tag-prefix", default="",
                        help="Prefix for non-B0 run tags; use a distinct value when re-running "
                             "an existing matrix under a different precision to avoid overwriting "
                             "checkpoints from the original runs")
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    configs = write_configs((ROOT / args.base).resolve(), out / "configs")
    if args.prepare_only:
        print(f"Prepared {len(configs)} settings")
        return 0
    partitions = ("internal",) if args.internal_only else ("internal", "external")
    failures = []
    for setting in args.settings:
        directory = out / setting
        directory.mkdir(exist_ok=True)
        tag = (args.b0_tag if setting == "B0"
               else f"{args.tag_prefix}{args.run_tag_prefix}_{setting.lower()}")
        config = configs[setting]
        train_args = ["--config", str(config), "--run-tag", tag]
        log = (ROOT / args.b0_log).resolve() if setting == "B0" and args.b0_log else directory / "train.log"
        if not (setting == "B0" and args.b0_log):
            marker = directory / "trained"
            if not marker.exists():
                if not run("train_teb.py", [*train_args, "--check-batches"],
                           log=directory / "batch_check.log", failures=failures):
                    continue
                if not run("train_teb.py", train_args, log=log, failures=failures):
                    continue
                marker.touch()
        try:
            checkpoint = best_checkpoint(log, tag)
        except (ValueError, OSError) as exc:
            print(str(exc), flush=True)
            failures.append(str(exc))
            continue
        common = ["--config", str(config), "--checkpoint", str(checkpoint), "--device", "cuda"]
        previous_failures = len(failures)
        for partition in partitions:
            result = directory / f"{partition}.json"
            splits = (["--splits", args.external_splits]
                      if partition == "external" else [])
            if not result.exists():
                run("teb_revision.py",
                    ["evaluate", *common, *splits, "--threshold", "0.5",
                     "--result-name", setting, "--output", str(result)],
                    log=directory / f"{partition}.log", failures=failures)
        if setting == "B0" and not args.skip_diagnostics:
            for size, precision in ((512, "fp16"), (512, "fp32"), (384, "fp16")):
                name = f"benchmark_{size}_{precision}"
                run("teb_revision.py",
                    ["benchmark", "--checkpoint", str(checkpoint), "--size", str(size),
                     "--internal-size", str(size), "--precision", precision, "--flops",
                     "--output", str(directory / f"{name}.json")],
                    log=directory / f"{name}.log", failures=failures)
            for stage in range(4):
                run("teb_revision.py",
                    ["diagnostics", *common, "--block", f"stages.{stage}.0",
                     "--output-dir", str(directory / f"diagnostics_stage{stage + 1}")],
                    log=directory / f"diagnostics_stage{stage + 1}.log", failures=failures)
            run("teb_gate_perturbations.py",
                [*common, "--output-dir", str(directory / "gate_perturbations")],
                log=directory / "gate_perturbations.log", failures=failures)
        status = "completed" if len(failures) == previous_failures else "analysis failures"
        print(f"{setting}: {status}", flush=True)
    for partition in partitions:
        results = [str(out / setting / f"{partition}.json") for setting in args.settings
                   if (out / setting / f"{partition}.json").is_file()]
        if results:
            export = "tables" if args.skip_diagnostics else "figures"
            run("teb_revision.py", [export, "--results", *results, "--output-dir",
                                   str(out / partition)], log=out / f"{partition}_{export}.log", failures=failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

"""Reproducible revision tools. Run --help for checkpoint-based workflows."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Read-only split/file readiness and checkpoint tensor inventory")
    audit.add_argument("--config", default="configs/base_config.yaml")
    audit.add_argument("--splits")
    audit.add_argument("--checkpoint-dir", default="checkpoints")
    audit.add_argument("--output", default="logs/teb_revision/audit.json")
    evaluate = commands.add_parser("evaluate", help="Evaluate a real checkpoint on a disjoint cohort")
    diagnostic = commands.add_parser("diagnostics", help="CKA and gates for the article three-branch TEB; checkpoint required")
    for command in (evaluate, diagnostic):
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--config", required=True)
        command.add_argument("--splits", help="Override configured split file")
        command.add_argument("--split", choices=("val", "test"), default="test")
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--site-id", help="Optional deidentified site_XX from audit; keep aliases stable")
    evaluate.add_argument("--model-name", default="teb_net")
    evaluate.add_argument("--result-name", help="Unique table/figure label; architecture uses --model-name")
    evaluate.add_argument("--threshold", type=float, required=True, help="Fixed validation-selected threshold; do not optimize on test")
    evaluate.add_argument("--pr-pixels-per-frame", type=int, default=512, help="Uniform sample/frame, 0=all pixels (can require much RAM)")
    evaluate.add_argument("--internal-size", type=int, help="Explicit ResizeAdapter size; default is model factory setting")
    evaluate.add_argument("--d4-tta", action="store_true", help="Average probabilities over eight rotations/reflections")
    evaluate.add_argument("--output", required=True)
    diagnostic.add_argument("--block", default="stages.0.0")
    diagnostic.add_argument("--model-name", choices=("teb_net", "teb_net_reconstructed"), default="teb_net")
    diagnostic.add_argument("--frames-per-patient", type=int, default=4)
    diagnostic.add_argument("--positions-per-frame", type=int, default=64)
    diagnostic.add_argument("--output-dir", required=True)
    for name in ("figures", "tables"):
        command = commands.add_parser(name, help="Export per-frame and per-case results from evaluation JSON")
        command.add_argument("--results", nargs="+", required=True)
        command.add_argument("--output-dir", required=True)
    bench = commands.add_parser("benchmark", help="Measure forward latency and throughput using the model’s SS2D operator")
    bench.add_argument("--model-name", default="teb_net")
    bench.add_argument("--checkpoint")
    bench.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    bench.add_argument("--size", type=int, default=512, help="External square input size")
    bench.add_argument("--internal-size", type=int)
    bench.add_argument("--batch-size", type=int, default=1)
    bench.add_argument("--warmup", type=int, default=30)
    bench.add_argument("--iterations", type=int, default=200)
    bench.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    bench.add_argument("--flops", action="store_true", help="Optional fvcore trace; unsupported ops mark result incomplete")
    bench.add_argument("--output", required=True)
    arch = commands.add_parser("architecture", help="Actual modules and parameters; static inspection, no CUDA forward")
    arch.add_argument("--size", type=int, help="Internal size for static shapes (default 512)")
    arch.add_argument("--model-name", choices=("teb_net", "teb_net_reconstructed"), default="teb_net")
    arch.add_argument("--output", help="Default output is specific to the selected model version")
    arch.add_argument("--markdown", help="Default report is specific to the selected model version")
    return result


def main(argv=None) -> int:
    cli = parser()
    args = vars(cli.parse_args(argv))
    command = args.pop("command")
    try:
        from src.analysis.results import write_json
        if command == "audit":
            from src.analysis.audit import audit_project
            output = args.pop("output")
            report = audit_project(**args)
            write_json(output, report)
            print(f"Wrote audit: {output}; cohort ready={report['cohort']['ready']}; "
                  f"TBM-named candidates={report['n_tbm_named_candidates']}; "
                  f"two-branch candidates={report['n_two_branch_hybrid_candidates']}")
        elif command == "evaluate":
            from src.analysis.evaluation import evaluate_checkpoint
            output = args.pop("output")
            write_json(output, evaluate_checkpoint(**args))
            print(f"Wrote real evaluation: {output}")
        elif command in ("figures", "tables"):
            from src.analysis.plots import export_results
            report = export_results(args["results"], args["output_dir"], figures=command == "figures")
            print(f"Wrote source tables{' and PNG/SVG figures' if command == 'figures' else ''}: {args['output_dir']}")
            if report["missing_pr"]:
                print(f"PR unavailable (no curve generated for these models): {', '.join(report['missing_pr'])}")
        elif command == "benchmark":
            from src.analysis.model_tools import benchmark_forward, build_model, checked_device
            checked_device(args["device"])
            output = args.pop("output")
            name, checkpoint, internal = args.pop("model_name"), args.pop("checkpoint"), args.pop("internal_size")
            model, provenance = build_model(name, checkpoint, internal)
            write_json(output, {"provenance": provenance, **benchmark_forward(model, **args)})
            print(f"Wrote measured benchmark: {output}")
        elif command == "architecture":
            from src.analysis.model_tools import architecture_report, architecture_markdown
            report = architecture_report(args["size"], args["model_name"])
            reconstructed = args["model_name"] != "teb_net_legacy"
            output = args["output"] or ("logs/teb_revision/reconstructed_architecture.json" if reconstructed else "logs/teb_revision/architecture.json")
            markdown = Path(args["markdown"] or ("docs/teb_net_reconstructed_architecture.md" if reconstructed else "docs/teb_net_current_architecture.md"))
            markdown.parent.mkdir(parents=True, exist_ok=True)
            markdown.write_text(architecture_markdown(report), encoding="utf-8")
            write_json(output, report)
            print(f"Wrote static {args['model_name']} report: {markdown} ({report['parameters']:,} parameters)")
        elif command == "diagnostics":
            from src.analysis.diagnostics import diagnose_checkpoint
            report = diagnose_checkpoint(**args)
            print(f"Wrote {report['implementation']} diagnostics: {args['output_dir']} ({report['n_patients']} patients)")
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
        cli.exit(2, f"{command} failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

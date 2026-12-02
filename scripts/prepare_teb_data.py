"""Reuse annotated FAH frames and add the other two centers without overwriting them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "sample", "prepare"), default="audit")
    parser.add_argument("--raw", default="data")
    parser.add_argument("--reuse-splits", default="data_processed/data_splits_filtered.json")
    parser.add_argument("--output", default="data_processed/teb_multicenter_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    from src.data.teb_cohort import build_cohort

    try:
        report = build_cohort(root=ROOT, raw=ROOT / args.raw, reuse=ROOT / args.reuse_splits,
                              output=ROOT / args.output, seed=args.seed, mode=args.mode)
    except (ValueError, OSError, KeyError) as exc:
        # Subject-level paths/identifiers stay in the local ignored manifests.
        detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        parser.exit(2, f"Data preparation failed: {detail}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

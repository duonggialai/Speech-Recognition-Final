"""Command-line entry point for BT2 baseline and advanced K-means."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from pipeline import BT2PipelineError, run_bt2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="assignments/bt2/config.yaml")
    parser.add_argument("--output-root", default="assignments/bt2/results")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--mode",
        choices=("baseline", "advanced"),
        default="baseline",
        help="Run only the mean-prototype baseline or the complete K=2..5 stage.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        output = run_bt2(
            Path(args.project_root),
            args.config,
            output_root=args.output_root,
            run_id=args.run_id,
            mode=args.mode,
        )
    except (BT2PipelineError, FileExistsError, ValueError) as exc:
        print(f"BT2 failed: {type(exc).__name__}: {exc}")
        return 2
    print(f"BT2 completed: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

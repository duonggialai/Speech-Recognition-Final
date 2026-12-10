"""Command-line entry point for the BT1 FFT baseline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from pipeline import BT1PipelineError, run_bt1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="assignments/bt1/config.yaml")
    parser.add_argument("--output-root", default="assignments/bt1/results")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--pre-emphasis",
        type=float,
        default=None,
        help="coefficient in [0, 1); applied after selecting the stable third",
    )
    parser.add_argument(
        "--magnitude-transform",
        choices=("linear", "log1p"),
        default=None,
        help="override the FFT magnitude transform for a controlled experiment",
    )
    parser.add_argument(
        "--frequency-smoothing-bins",
        type=int,
        default=None,
        help="positive odd moving-average width; 1 disables smoothing",
    )
    parser.add_argument(
        "--normalization",
        choices=("none", "l2"),
        default=None,
        help="override the config for a controlled experiment",
    )
    parser.add_argument(
        "--n-fft",
        action="append",
        type=int,
        choices=(512, 1024, 2048),
        help="repeat to run selected required sizes; default runs all three",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        output = run_bt1(
            Path(args.project_root),
            args.config,
            output_root=args.output_root,
            run_id=args.run_id,
            n_ffts=args.n_fft,
            pre_emphasis=args.pre_emphasis,
            magnitude_transform=args.magnitude_transform,
            frequency_smoothing_bins=args.frequency_smoothing_bins,
            normalization=args.normalization,
        )
    except (BT1PipelineError, FileExistsError, ValueError) as exc:
        print(f"BT1 failed: {type(exc).__name__}: {exc}")
        return 2
    print(f"BT1 completed: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

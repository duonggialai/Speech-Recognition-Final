"""Stage 1 command-line interface."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

import yaml

from speechlab.config import load_config
from speechlab.data.manifest import load_vowel_manifest, manifest_summary
from speechlab.evaluation.exports import export_environment, export_manifest


def _audit(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = load_config(config_path, project_root=project_root)
    vowels = config["data"]["vowels"]
    rows = load_vowel_manifest(
        project_root,
        vowels["split_manifest"],
        expected_files_per_split=int(vowels["expected_files_per_split"]),
        expected_speakers_per_split=int(vowels["expected_speakers_per_split"]),
    )
    summary = manifest_summary(rows)
    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = project_root / output
        output.mkdir(parents=True, exist_ok=True)
        export_manifest(output / "dataset_manifest.csv", rows)
        export_environment(output / "environment.json")
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (output / "config.yaml").write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        split_source = project_root / vowels["split_manifest"]
        shutil.copyfile(split_source, output / "split_manifest.csv")
        (output / "RUN_SUMMARY.md").write_text(
            "# Stage 1 dataset audit\n\n"
            f"- Total files: {summary['total']}\n"
            f"- Train: {summary['train']}\n"
            f"- Test: {summary['test']}\n"
            "- Result: PASS\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="speechlab")
    parser.add_argument("--project-root", default=".")
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit", help="validate the vowel manifest")
    audit.add_argument("--config", default="configs/common.yaml")
    audit.add_argument("--output", default=None)
    audit.set_defaults(handler=_audit)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

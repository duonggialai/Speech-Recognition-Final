"""Run BT3 Stage 01 EDA without changing the source WAV dataset."""

from __future__ import annotations

import argparse
import logging
import platform
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy
import scipy
import yaml

from .analysis import inspect, integrity, load_manifest, summarize, write_csv, write_json
from .plots import distribution_plots, waveform_plots


def main(argv: list[str] | None = None) -> int:
    """Generate reproducible Stage 01 tables, figures, and run provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--dataset-root", type=Path, help="Override dataset root, relative to project root")
    parser.add_argument("--output", type=Path, help="Output directory, relative to project root")
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.dataset_root:
        cfg["dataset_root"] = str(args.dataset_root)
    out = args.output or Path("results/bt3/stage01")
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / "run.log", encoding="utf-8"), logging.StreamHandler()], format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger(__name__)
    shutil.copyfile(args.config, out / "source_config.yaml")
    write_json(out / "effective_config.json", cfg)
    (out / "environment.txt").write_text(f"Python: {platform.python_version()}\nPlatform: {platform.platform()}\nNumPy: {numpy.__version__}\nSciPy: {scipy.__version__}\nMatplotlib: {matplotlib.__version__}\nPyYAML: {yaml.__version__}\n", encoding="utf-8")
    manifest_path = root / cfg["split_manifest"]
    manifest = load_manifest(root, manifest_path)
    shutil.copyfile(manifest_path, out / "split_manifest.csv")
    log.info("Loaded %d official manifest rows", len(manifest))
    metadata, audio, issues = inspect(root, manifest, cfg)
    leak = integrity(metadata)
    summary = summarize(metadata, audio, issues, cfg["expected_files"])
    summary["manifest_rows"] = len(manifest)
    summary["seed"] = cfg["seed"]
    write_csv(out / "dataset_metadata.csv", metadata, list(metadata[0]))
    write_csv(out / "audio_quality.csv", audio, list(audio[0]) if audio else ["file_path", "split", "speaker_id", "vowel_label"])
    write_csv(out / "dataset_issues.csv", issues, ["file_path", "issue", "detail"])
    write_json(out / "dataset_summary.json", summary)
    write_json(out / "data_leakage_report.json", leak)
    figures = out / "figures"
    distribution_plots(metadata, audio, figures)
    waveform_plots(root, metadata, issues, figures, cfg["seed"])
    for split in ("train", "test", "all"):
        s = summary["groups"][split]
        log.info("%s: expected=%d total=%d success=%d failed=%d speakers=%d", split, s["n_expected"], s["n_total"], s["n_success"], s["n_failed"], s["n_speakers"])
    log.info("issues=%d, figures=%d", len(issues), len(list(figures.glob("*.png"))))
    if any(summary["groups"][s]["n_total"] != cfg["expected_files"][s] for s in ("train", "test")):
        log.error("Manifest count differs from official split expectation")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

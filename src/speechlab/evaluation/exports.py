"""Stable CSV/JSON/environment exports."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import platform
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from speechlab.data.manifest import ManifestRow

from .metrics import MetricsBundle, PredictionRecord


def _write_dataclass_csv(path: Path, rows: Sequence[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("cannot export an empty CSV without a schema")
    dictionaries = [asdict(row) if is_dataclass(row) else dict(row) for row in rows]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dictionaries[0]))
        writer.writeheader()
        writer.writerows(dictionaries)


def export_manifest(path: str | Path, rows: Sequence[ManifestRow]) -> Path:
    output = Path(path)
    _write_dataclass_csv(output, rows)
    return output


def export_predictions(
    path: str | Path, rows: Sequence[PredictionRecord]
) -> Path:
    output = Path(path)
    _write_dataclass_csv(output, rows)
    return output


def export_metrics(path: str | Path, metrics: MetricsBundle) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def export_environment(
    path: str | Path,
    packages: Iterable[str] = (
        "numpy",
        "scipy",
        "librosa",
        "soundfile",
        "scikit-learn",
        "hmmlearn",
        "pandas",
        "matplotlib",
        "pyyaml",
    ),
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "NOT_INSTALLED"
    payload: Mapping[str, object] = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output

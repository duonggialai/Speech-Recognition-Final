"""Shared read-only source loading and output helpers for the explanatory study."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import yaml

from assignments.bt3.stage04.pilot import load_features

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "results/bt3/stage05_06/final_20261208"
OUT = ROOT / "results/bt3/stage08/study_20261208"
LABELS = "aeiou"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path, encoding: str = "utf-8") -> list[dict]:
    with path.open(encoding=encoding, newline="") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not values:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(values)


def json_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def setup() -> dict:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(name) not in (None, "1"):
            raise ValueError(f"set {name}=1 in fresh terminal before running")
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_file = Path(__file__).with_name("protocol.yaml")
    protocol = yaml.safe_load(protocol_file.read_text(encoding="utf-8"))
    copy = OUT / "protocol.yaml"
    if copy.exists() and sha(copy) != sha(protocol_file):
        raise ValueError("Stage08 protocol changed after first run")
    if not copy.exists():
        copy.write_bytes(protocol_file.read_bytes())
    base = json.loads((ROOT / "results/bt3/stage07_handoff/handoff_20261208/BASELINE_SHA256.json").read_text(encoding="utf-8"))
    expanded = dict(base["files"])
    for path in sorted((SOURCE / "cv/jobs").glob("*.joblib")):
        expanded[path.relative_to(SOURCE).as_posix()] = sha(path)
    if len(expanded) != 123:
        raise ValueError(f"expected 15 locked sources + 108 CV checkpoints, got {len(expanded)}")
    baseline_path = OUT / "SOURCE_SHA256.json"
    if baseline_path.exists():
        expected = json.loads(baseline_path.read_text(encoding="utf-8"))
        if expected["files"] != expanded:
            raise ValueError("locked source files changed")
    else:
        json_write(baseline_path, {"source_run": base["source_run"], "files": expanded})
    return protocol


def verify_sources() -> None:
    baseline = json.loads((OUT / "SOURCE_SHA256.json").read_text(encoding="utf-8"))
    for name, digest in baseline["files"].items():
        if sha(SOURCE / name) != digest:
            raise ValueError(f"locked artifact changed: {name}")


def fold_rows() -> list[dict]:
    rows = read(SOURCE / "cv/fold_manifest.csv")
    if len(rows) != 140 or len({r["sample_id"] for r in rows}) != 140:
        raise ValueError("invalid fold manifest")
    for fold in range(4):
        fit = [r for r in rows if int(r["validation_fold"]) != fold]
        val = [r for r in rows if int(r["validation_fold"]) == fold]
        if len(fit) != 105 or len(val) != 35 or {r["speaker_id"] for r in fit} & {r["speaker_id"] for r in val}:
            raise ValueError("speaker leakage")
    return rows


def sequences(dim: int, rows: list[dict] | None = None) -> dict[str, np.ndarray]:
    rows = rows or fold_rows()
    cfg = yaml.safe_load((SOURCE / "cv/protocol.yaml").read_text(encoding="utf-8"))
    feature = yaml.safe_load((SOURCE / "cv/stage02_config.yaml").read_text(encoding="utf-8"))
    return load_features(ROOT, cfg, feature, "full_speech", dim, rows)


def checkpoint(d: int, s: int, m: int, fold: int) -> dict:
    value = joblib.load(SOURCE / f"cv/jobs/D{d}_S{s}_M{m}_F{fold}.joblib")
    if (value["dimensions"], value["states"], value["mixtures"], value["fold"]) != (d, s, m, fold):
        raise ValueError("checkpoint spec mismatch")
    return value


def scores(models: dict, x: np.ndarray) -> dict[str, float]:
    return {label: float(models[label].score(x)) for label in LABELS}


def result(scores_: dict[str, float], true: str) -> dict:
    if len(scores_) != 5 or not np.isfinite(list(scores_.values())).all():
        return {"status": "failed", "predicted_label": "", "correct": 0, "true_rank": "", "margin_top1_top2": "", "true_margin": ""}
    ordered = sorted(LABELS, key=lambda k: scores_[k], reverse=True)
    return {"status": "ok", "predicted_label": ordered[0], "correct": int(ordered[0] == true),
            "true_rank": ordered.index(true) + 1, "margin_top1_top2": scores_[ordered[0]] - scores_[ordered[1]],
            "true_margin": scores_[true] - max(scores_[k] for k in LABELS if k != true)}

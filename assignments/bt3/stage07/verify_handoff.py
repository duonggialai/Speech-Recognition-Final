"""Read-only checks for the Stage07 BT3 handoff."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results/bt3/stage05_06/final_20261208"
HANDOFF = ROOT / "results/bt3/stage07_handoff/handoff_20261208"
DOCS = ROOT / "assignments/bt3/docs"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    baseline = json.loads((HANDOFF / "BASELINE_SHA256.json").read_text(encoding="utf-8"))
    for name, expected in baseline["files"].items():
        assert digest(RUN / name) == expected, name
    checks = json.loads((HANDOFF / "FIGURE_CHECKS.json").read_text(encoding="utf-8"))
    assert len(checks["viterbi_checks"]) == 5
    assert len(checks["figure_sha256"]) == 9
    assert checks["max_x_pixel_deviation_all_figures"] < 1
    for name, expected in checks["figure_sha256"].items():
        assert digest(HANDOFF / "figures" / name) == expected, name
    selected = {
        "stage07_viterbi_aligned_42FQT_e.png": "viterbi_aligned_test_42FQT_e.png",
        "stage07_tradeoff_per_hmm.png": "tradeoff_per_hmm.png",
        "stage07_grid_heatmaps_eligible.png": "grid_heatmaps_eligible.png",
        "stage07_confusion_captioned.png": "confusion_highlight_captioned.png",
        "stage07_em_captioned.png": "em_final_five_panel_captioned.png",
    }
    for asset, figure in selected.items():
        assert digest(DOCS / "assets" / asset) == checks["figure_sha256"][figure], asset
    model = joblib.load(RUN / "retrain/final_bundle.joblib")
    assert len(model["models"]) == 5 and set(model["models"]) == set("aeiou")
    assert len(table(RUN / "retrain/fit_status.csv")) == 5
    assert len(table(RUN / "test/test_predictions.csv")) == 70
    assert len(table(RUN / "test/viterbi_selection.csv")) == 5
    assert len(table(RUN / "test/viterbi_status.csv")) == 5
    assert len(table(RUN / "cv/grid_summary.csv")) == 27
    for doc in (DOCS / "BT3_REPORT_READY.md", DOCS / "BT3_PRESENTATION_OUTLINE.md",
                DOCS / "BT3_FINAL_FIGURE_INDEX.md", ROOT / "assignments/bt3/STAGE07_HANDOFF_REPORT.md"):
        body = doc.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", body):
            if "://" not in target:
                assert (doc.parent / target).exists(), f"{doc}: {target}"
    print(json.dumps({"result": "passed", "original_hashes": len(baseline["files"]),
                      "figures": len(checks["figure_sha256"]), "models": len(model["models"]),
                      "test_predictions": 70, "viterbi": 5}, ensure_ascii=False))


if __name__ == "__main__":
    main()

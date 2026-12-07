"""Read-only consistency audit of the locked CV, retrain and final test artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from assignments.bt3.stage05_06.run_cv import LABELS, sha


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify(out: Path) -> dict:
    cv, retrain, test = (out / name for name in ("cv", "retrain", "test"))
    lock = json.loads((cv / "MODEL_SELECTION_LOCK.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "FINAL_RUN_MANIFEST.json").read_text(encoding="utf-8"))
    metrics = json.loads((test / "test_metrics.json").read_text(encoding="utf-8"))
    bundle = joblib.load(retrain / "final_bundle.joblib")
    assert manifest["status"] == "complete"
    assert lock["selected_by_train_cv"] is True and lock["retrained_on_full_train"] is False and lock["test_evaluated"] is False
    assert manifest["retrained_on_full_train"] is True and manifest["test_evaluated"] is True
    assert sha(cv / "MODEL_SELECTION_LOCK.json") == manifest["model_selection_lock_sha256"] == metrics["lock_sha256"] == bundle["lock_sha256"]
    assert sha(retrain / "final_bundle.joblib") == manifest["bundle_sha256"] == metrics["bundle_sha256"]
    assert lock["selected"] == manifest["selected"] == metrics["selected"] == bundle["selected"]
    assert set(bundle["models"]) == set(LABELS)

    cv_summary = rows(cv / "grid_summary.csv")
    cv_fold = rows(cv / "grid_fold_metrics.csv")
    cv_pred = rows(cv / "grid_predictions.csv")
    cv_fit = rows(cv / "grid_fit_status.csv")
    assert (len(cv_summary), len(cv_fold), len(cv_pred), len(cv_fit)) == (27, 108, 3780, 540)
    selected = lock["selected"]
    chosen = [r for r in cv_summary if all(int(r[k]) == selected[k] for k in ("dimensions", "states", "mixtures"))]
    assert len(chosen) == 1 and int(chosen[0]["n_correct"]) == lock["n_correct"] == manifest["cv"]["n_correct"]
    assert all(r["model_selection_eligible"] == "True" for r in cv_summary)
    assert all(r["fit_valid"] == "True" and r["fit_warning"] == "False" for r in cv_fit)

    final_fit = rows(retrain / "fit_status.csv")
    final_history = rows(retrain / "em_history.csv")
    assert len(final_fit) == 5 and {r["label"] for r in final_fit} == set(LABELS)
    assert all(r["fit_valid"] == "True" and r["fit_warning"] == "False" and int(r["n_sequences"]) == 28 for r in final_fit)
    assert Counter(r["label"] for r in final_history) == {r["label"]: int(next(x for x in rows(retrain / "diagnostics.csv") if x["label"] == r["label"])["iterations"]) for r in final_fit}
    assert all((retrain / "figures" / f"em_final_{label}.png").exists() for label in LABELS)

    predictions = rows(test / "test_predictions.csv")
    score_rows = rows(test / "test_scores.csv")
    status_rows = rows(test / "test_processing_status.csv")
    confusion = rows(test / "confusion_matrix.csv")
    selection = rows(test / "viterbi_selection.csv")
    paths = rows(test / "viterbi_paths.csv")
    path_status = rows(test / "viterbi_status.csv")
    assert len(predictions) == len(score_rows) == len(status_rows) == 70
    assert len({r["sample_id"] for r in predictions}) == 70
    assert all(r["status"] == "ok" and r["official_split"] == "test" for r in predictions)
    assert all(np.isfinite([float(r[f"score_{label}"]) for label in LABELS]).all() for r in predictions)
    correct = sum(int(r["correct"]) for r in predictions)
    assert correct == metrics["n_correct"] == manifest["test"]["n_correct"] == 67
    assert metrics["n_expected"] == metrics["n_success"] == 70 and metrics["n_failed"] == 0
    matrix = np.array([[int(next(r for r in confusion if r["true_label"] == true)[f"pred_{pred}"]) for pred in LABELS] for true in LABELS])
    assert int(matrix.sum()) == 70 and int(np.trace(matrix)) == correct
    assert len(selection) == len(path_status) == 5 and len({r["sample_id"] for r in selection}) == 5
    assert {r["sample_id"] for r in selection} == {r["sample_id"] for r in path_status}
    assert all(r["status"] == "ok" for r in path_status)
    by_id = {r["sample_id"]: r for r in predictions}
    for item in path_status:
        sid = item["sample_id"]
        group = [r for r in paths if r["sample_id"] == sid]
        assert len(group) == int(item["T"]) == int(by_id[sid]["T"])
        assert item["predicted_label"] == by_id[sid]["predicted_label"]
        states = np.array([int(r["state_0_based"]) for r in group])
        times = np.array([float(r["time_seconds"]) for r in group])
        assert np.array_equal([int(r["frame_index"]) for r in group], np.arange(len(group)))
        assert (states >= 0).all() and (states < selected["states"]).all()
        assert np.isin(np.diff(states), (0, 1)).all() and np.all(np.diff(times) > 0)
        expected_times = (int(by_id[sid]["full_start"]) + np.arange(len(group)) * bundle["feature_config"]["hop_samples"] + bundle["feature_config"]["frame_samples"] / 2) / bundle["feature_config"]["sample_rate"]
        np.testing.assert_allclose(times, expected_times, rtol=0, atol=1e-12)
        assert (test / "figures" / f"viterbi_{sid.replace('/', '_')}.png").exists()
    return {"result": "passed", "cv_candidates": 27, "cv_fits": 540, "cv_oof": 3780,
            "retrain_models": 5, "retrain_sequences_per_class": 28,
            "test_predictions": 70, "test_correct": correct, "test_failed": 0,
            "viterbi_selected": 5, "viterbi_paths_checked": len(paths),
            "lock_sha256": metrics["lock_sha256"], "bundle_sha256": metrics["bundle_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id", default="final_20261208")
    args = parser.parse_args()
    out = args.project_root.resolve() / "results/bt3/stage05_06" / args.run_id
    print(json.dumps(verify(out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

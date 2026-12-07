"""Verify a completed Stage 04 run and produce selected diagnostic figures."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from assignments.bt3.stage01.analysis import write_csv, write_json
from assignments.bt3.stage04.pilot import LABELS, load_features
from assignments.bt3.stage03.model import fit_class


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def verify(root: Path, out: Path) -> dict:
    cfg = yaml.safe_load((out / "protocol.yaml").read_text(encoding="utf-8"))
    feature_cfg = yaml.safe_load((root / "results/bt3/stage02" / cfg["stage02_run"] / "config.yaml").read_text(encoding="utf-8"))
    folds = rows(out / "fold_manifest.csv")
    predictions = rows(out / "pilot_predictions.csv")
    summary = rows(out / "pilot_summary.csv")
    assert len(folds) == 140 and len(summary) == 16 and len(predictions) == 2240
    assert all(r["status"] == "complete" and int(r["n_total"]) == 140 and int(r["n_success"]) == 140 for r in summary)
    assert len({r["speaker_id"] for r in folds}) == 28
    assert Counter(int(r["validation_fold"]) for r in folds) == {i: 35 for i in range(4)}
    cache = {}
    checked_scores = 0
    scaler_checks = 0
    model_checks = 0
    for pipeline in range(4):
        region = "full_speech" if pipeline in (0, 2) else "stable_third"
        scaled = pipeline in (2, 3)
        for anchor, spec in enumerate(cfg["anchors"]):
            key = region, spec["dimensions"]
            if key not in cache:
                cache[key] = load_features(root, cfg, feature_cfg, *key, folds)
            sequences = cache[key]
            group = [r for r in predictions if int(r["pipeline"]) == pipeline and int(r["anchor"]) == anchor]
            assert len(group) == 140 and Counter(r["sample_id"] for r in group) == {r["sample_id"]: 1 for r in folds}
            assert sum(int(r["correct"]) for r in group) == int(summary[pipeline * 4 + anchor]["n_correct"])
            for fold in range(4):
                job = joblib.load(out / "jobs" / f"P{pipeline}_A{anchor}_F{fold}.joblib")
                fit = [r for r in folds if int(r["validation_fold"]) != fold]
                val = [r for r in folds if int(r["validation_fold"]) == fold]
                assert len(fit) == 105 and len(val) == 35
                assert not ({r["speaker_id"] for r in fit} & {r["speaker_id"] for r in val})
                assert len(job["models"]) == 5 and all(r["fit_valid"] for r in job["fit_status"])
                assert not ({*job["fit_speakers"]} & {*job["val_speakers"]})
                scaler = job["scaler"]
                if scaled:
                    assert scaler is not None
                    fit_frames = np.vstack([sequences[r["sample_id"]] for r in fit])
                    assert int(scaler.n_samples_seen_) == len(fit_frames) == job["scaler_n_samples"]
                    np.testing.assert_allclose(scaler.mean_, fit_frames.mean(axis=0), rtol=1e-10, atol=1e-10)
                    np.testing.assert_allclose(scaler.var_, fit_frames.var(axis=0), rtol=1e-10, atol=1e-10)
                    assert np.isfinite(scaler.scale_).all() and (scaler.scale_ > 0).all()
                    scaler_checks += 1
                else:
                    assert scaler is None and job["scaler_n_samples"] == 0
                for model in job["models"].values():
                    assert model.startprob_[0] == 1 and np.all(model.startprob_[1:] == 0)
                    allowed = np.eye(spec["states"], dtype=bool) | np.eye(spec["states"], k=1, dtype=bool)
                    assert np.all(model.transmat_[~allowed] == 0)
                    assert np.isfinite(model.covars_).all() and np.min(model.covars_) > 0
                    model_checks += 1
                for r in group:
                    if int(r["fold"]) != fold:
                        continue
                    seq = sequences[r["sample_id"]]
                    x = scaler.transform(seq) if scaler is not None else seq
                    for label, model in job["models"].items():
                        np.testing.assert_allclose(model.score(x), float(r[f"score_{label}"]), rtol=1e-10, atol=1e-8)
                        checked_scores += 1
    return {"jobs": 64, "fits": model_checks, "oof_predictions": len(predictions), "roundtrip_scores": checked_scores,
            "scalers_checked_on_fit_fold_only": scaler_checks, "speaker_overlap": 0, "result": "passed"}


def plot_outputs(root: Path, out: Path) -> None:
    predictions = rows(out / "pilot_predictions.csv")
    summary = rows(out / "pilot_summary.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    correct = np.array([[int(summary[p * 4 + a]["n_correct"]) for a in range(4)] for p in range(4)])
    ax.imshow(correct, cmap="Blues", vmin=0, vmax=140)
    for p in range(4):
        for a in range(4):
            ax.text(a, p, f"{correct[p, a]}/140", ha="center", va="center", color="white")
    ax.set(xticks=range(4), xticklabels=["D13/M1", "D13/M2", "D39/M1", "D39/M2"],
           yticks=range(4), yticklabels=[f"P{i}" for i in range(4)], title="OOF correct counts (train only)")
    fig.tight_layout(); fig.savefig(out / "figures/pilot_heatmap.png", dpi=220); plt.close(fig)
    # One representative fixed anchor makes the region/scaler contrast legible.
    anchor = 0
    matrix_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), sharex=True, sharey=True)
    for pipeline, ax in enumerate(axes.flat):
        group = [r for r in predictions if int(r["pipeline"]) == pipeline and int(r["anchor"]) == anchor]
        matrix = np.array([[sum(r["true_label"] == true and r["predicted_label"] == pred for r in group) for pred in LABELS] for true in LABELS])
        for i, true in enumerate(LABELS):
            for j, pred in enumerate(LABELS):
                matrix_rows.append({"pipeline": pipeline, "anchor": anchor, "true_label": true, "predicted_label": pred, "count": int(matrix[i, j])})
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i, j] > 14 else "black")
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=28)
        ax.set(title=f"P{pipeline} | D13/M1 | {np.trace(matrix)}/140", xticks=range(5), xticklabels=list(LABELS), yticks=range(5), yticklabels=list(LABELS), xlabel="Predicted", ylabel="True")
    fig.tight_layout(); fig.savefig(out / "figures/oof_confusions_anchor0.png", dpi=220); plt.close(fig)
    # Full 16 matrices are retained as a machine-readable table.
    for pipeline in range(4):
        for anchor in range(1, 4):
            group = [r for r in predictions if int(r["pipeline"]) == pipeline and int(r["anchor"]) == anchor]
            for true in LABELS:
                for pred in LABELS:
                    matrix_rows.append({"pipeline": pipeline, "anchor": anchor, "true_label": true, "predicted_label": pred,
                                        "count": sum(r["true_label"] == true and r["predicted_label"] == pred for r in group)})
    write_csv(out / "confusion_matrices.csv", matrix_rows, ["pipeline", "anchor", "true_label", "predicted_label", "count"])

    audit = rows(root / "results/bt3/stage04/prior_audit_20261208/prior_history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, spec in zip(axes, ("small", "large")):
        for policy in ("stage03_prior", "neutral_ml"):
            points = [r for r in audit if r["spec"] == spec and r["label"] == "a" and r["policy"] == policy]
            ax.plot([int(r["iteration"]) for r in points], [float(r["log_likelihood"]) for r in points], label=policy)
        ax.set(title=f"/a/ fold 0 | {spec}", xlabel="EM iteration", ylabel="Raw total log likelihood")
        ax.legend()
    fig.tight_layout(); fig.savefig(out / "figures/prior_audit_a.png", dpi=220); plt.close(fig)

    paired = rows(out / "paired_errors.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    for anchor in range(4):
        sub = [r for r in paired if int(r["anchor"]) == anchor]
        fixed = sum(r["P0_correct"] == "0" and r["P1_correct"] == "1" for r in sub)
        harmed = sum(r["P0_correct"] == "1" and r["P1_correct"] == "0" for r in sub)
        ax.bar(anchor - .18, fixed, width=.34, color="#1676ad", label="fixed vs P0" if anchor == 0 else None)
        ax.bar(anchor + .18, harmed, width=.34, color="#d46b33", label="harmed vs P0" if anchor == 0 else None)
    ax.set(xticks=range(4), xticklabels=["D13/M1", "D13/M2", "D39/M1", "D39/M2"], ylabel="Paired files / 140",
           title="P1 versus P0 (same OOF files)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "figures/paired_errors.png", dpi=220); plt.close(fig)


def check_seed_effect(root: Path, out: Path) -> list[dict]:
    """Compare actual model parameters from two nominal seeds on fold 0 fit data."""
    cfg = yaml.safe_load((out / "protocol.yaml").read_text(encoding="utf-8"))
    feature_cfg = yaml.safe_load((root / "results/bt3/stage02" / cfg["stage02_run"] / "config.yaml").read_text(encoding="utf-8"))
    folds = rows(out / "fold_manifest.csv")
    results = []
    for spec in ({"dimensions": 13, "states": 3, "mixtures": 1}, {"dimensions": 39, "states": 5, "mixtures": 3}):
        features = load_features(root, cfg, feature_cfg, "full_speech", spec["dimensions"], folds)
        sequences = [features[r["sample_id"]] for r in folds if r["validation_fold"] != "0" and r["label"] == "a"]
        em = {**cfg["em"], "covariance_prior": cfg["covariance_prior"], "covariance_weight": cfg["covariance_weight"]}
        first, first_diag = fit_class(sequences, spec, em, 42)
        second, second_diag = fit_class(sequences, spec, em, 2026)
        names = ("startprob_", "transmat_", "weights_", "means_", "covars_")
        same_parameters = all(np.array_equal(getattr(first, name), getattr(second, name)) for name in names)
        same_history = np.array_equal(first_diag["history"], second_diag["history"])
        digest = hashlib.sha256(b"".join(np.ascontiguousarray(getattr(first, name)).tobytes() for name in names)).hexdigest()
        results.append({"dimensions": spec["dimensions"], "states": spec["states"], "mixtures": spec["mixtures"],
                        "seed_42_equals_2026_parameters": same_parameters, "same_em_history": same_history,
                        "parameter_sha256": digest, "iterations": first_diag["iterations"]})
        assert same_parameters and same_history
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id", default="pilot_20261208")
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = root / "results/bt3/stage04" / args.run_id
    evidence = verify(root, out)
    write_json(out / "verification.json", evidence)
    write_json(out / "init_seed_check.json", check_seed_effect(root, out))
    plot_outputs(root, out)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()

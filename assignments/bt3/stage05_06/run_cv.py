"""Run the locked BT3 27-config, four-speaker-fold GMM-HMM grid."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy, sklearn, hmmlearn, yaml

from assignments.bt3.stage01.analysis import write_csv, write_json
from assignments.bt3.stage03.model import fit_class
from assignments.bt3.stage04.pilot import load_features

LABELS = "aeiou"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path, encoding="utf-8") -> list[dict]:
    with path.open(encoding=encoding, newline="") as file:
        return list(csv.DictReader(file))


def free_parameters(d: int, s: int, m: int) -> int:
    # Diagonal mean+variance, mixture simplex and S-1 learned transition rows.
    return s * (2 * d * m + m - 1) + s - 1


def job(root: Path, fold_rows: list[dict], seq: dict, spec: dict, fold: int, cfg: dict) -> dict:
    fit = [r for r in fold_rows if int(r["validation_fold"]) != fold]
    val = sorted((r for r in fold_rows if int(r["validation_fold"]) == fold), key=lambda r: r["sample_id"])
    if len(fit) != 105 or len(val) != 35 or {r["speaker_id"] for r in fit} & {r["speaker_id"] for r in val}:
        raise ValueError("speaker fold overlap/count")
    em = {**cfg["em"], "covariance_prior": cfg["covariance"]["prior"], "covariance_weight": cfg["covariance"]["weight"]}
    models, statuses, diagnostics, histories = {}, [], [], []
    for label in LABELS:
        ids = [r["sample_id"] for r in fit if r["label"] == label]
        sequences = [seq[sid] for sid in ids]
        try:
            model, diag = fit_class(sequences, spec, em, cfg["seed"])
            models[label] = model
            deltas = [x for x in diag["deltas"][1:] if x is not None]
            declines = [x for x in deltas if x < cfg["warning_delta_total"]]
            warning = bool(declines or diag["stop_reason"] == "max_iter")
            statuses.append({"label": label, "fit_valid": True, "fit_warning": warning,
                             "model_selection_eligible": not declines, "stop_reason": diag["stop_reason"],
                             "n_sequences": len(ids), "n_frames": sum(map(len, sequences)), "error": ""})
            diagnostics.append({"label": label, "iterations": diag["iterations"], "stop_reason": diag["stop_reason"],
                                "fit_seconds": diag["fit_seconds"], "final_train_score": diag["train_score_after_update"],
                                "min_covariance": diag["min_covariance"], "min_mixture_weight": diag["min_mixture_weight"],
                                "min_state_occupancy": min(diag["state_occupancy"]),
                                "min_mixture_occupancy": min(min(x) for x in diag["mixture_occupancy"]),
                                "state_occupancy": diag["state_occupancy"], "mixture_occupancy": diag["mixture_occupancy"],
                                "min_delta_total": min(deltas) if deltas else None,
                                "min_delta_per_frame": min(deltas) / sum(map(len, sequences)) if deltas else None,
                                "decline_count": len(declines), "tiny_decline_count": sum(x < 0 for x in deltas)})
            histories.extend({"label": label, "iteration": i, "log_likelihood": v,
                              "delta_total": diag["deltas"][i-1],
                              "delta_per_frame": diag["deltas"][i-1] / sum(map(len, sequences)) if i > 1 else None}
                             for i, v in enumerate(diag["history"], 1))
        except Exception as exc:
            statuses.append({"label": label, "fit_valid": False, "fit_warning": False,
                             "model_selection_eligible": False, "stop_reason": "failed",
                             "n_sequences": len(ids), "n_frames": sum(map(len, sequences)),
                             "error": f"{type(exc).__name__}: {exc}"})
    predictions = []
    for row in val:
        sid = row["sample_id"]
        item = {"sample_id": sid, "speaker_id": row["speaker_id"], "fold": fold,
                "true_label": row["label"], "T": len(seq[sid]), "status": "failed", "error": ""}
        if len(models) != 5:
            item["error"] = "one or more class models invalid"
        else:
            try:
                scores = {label: models[label].score(seq[sid]) for label in LABELS}
                if not np.isfinite(list(scores.values())).all():
                    raise ValueError("nonfinite Forward score")
                predicted = max(LABELS, key=lambda label: scores[label])
                item.update(status="ok", predicted_label=predicted, correct=int(predicted == row["label"]),
                            **{f"score_{label}": scores[label] for label in LABELS})
            except Exception as exc:
                item["error"] = f"{type(exc).__name__}: {exc}"
        predictions.append(item)
    return {"models": models, "fit_status": statuses, "diagnostics": diagnostics,
            "em_history": histories, "predictions": predictions,
            "fit_speakers": sorted({r["speaker_id"] for r in fit}), "val_speakers": sorted({r["speaker_id"] for r in val})}


def export(out: Path, jobs: list[dict], cfg: dict, fingerprint: str, source_hashes: dict) -> dict | None:
    pred, status, diag, history, folds, summary, per_class, confusion = [], [], [], [], [], [], [], []
    for j in jobs:
        meta = {k: j[k] for k in ("dimensions", "states", "mixtures", "fold")}
        pred.extend({**meta, **r} for r in j["predictions"])
        status.extend({**meta, **r} for r in j["fit_status"])
        diag.extend({**meta, **r} for r in j["diagnostics"])
        history.extend({**meta, **r} for r in j["em_history"])
        p = j["predictions"]
        folds.append({**meta, "n_expected": 35, "n_success": sum(r["status"] == "ok" for r in p),
                      "n_failed": sum(r["status"] != "ok" for r in p),
                      "n_correct": sum(r.get("correct") == 1 for r in p),
                      "accuracy": sum(r.get("correct") == 1 for r in p) / 35,
                      "fit_failures": sum(not r["fit_valid"] for r in j["fit_status"]),
                      "fit_warnings": sum(r["fit_warning"] for r in j["fit_status"]),
                      "max_iter": sum(r["stop_reason"] == "max_iter" for r in j["fit_status"]),
                      "fit_seconds": sum(r["fit_seconds"] for r in j["diagnostics"])})
    for d in cfg["dimensions"]:
        for s in cfg["states"]:
            for m in cfg["mixtures"]:
                key = (d, s, m)
                pp = [r for r in pred if (r["dimensions"], r["states"], r["mixtures"]) == key]
                ff = [r for r in folds if (r["dimensions"], r["states"], r["mixtures"]) == key]
                ss = [r for r in status if (r["dimensions"], r["states"], r["mixtures"]) == key]
                dd = [r for r in diag if (r["dimensions"], r["states"], r["mixtures"]) == key]
                complete = len(pp) == 140 and len({r["sample_id"] for r in pp}) == 140 and len(ff) == 4 and all(r["n_success"] == 35 and r["fit_failures"] == 0 for r in ff)
                warning_count = sum(r["fit_warning"] for r in ss)
                likelihood_warning = any(r["model_selection_eligible"] is False and r["fit_valid"] for r in ss)
                eligible = complete and not likelihood_warning
                reason = "eligible" if eligible else ("likelihood_decrease" if likelihood_warning else "incomplete_or_invalid")
                row = {"dimensions": d, "states": s, "mixtures": m,
                       "free_parameters": free_parameters(d, s, m), "n_expected": 140,
                       "n_total": len(pp), "n_success": sum(r["status"] == "ok" for r in pp),
                       "n_failed": sum(r["status"] != "ok" for r in pp),
                       "n_correct": sum(r.get("correct") == 1 for r in pp),
                       "accuracy": sum(r.get("correct") == 1 for r in pp) / 140 if complete else "",
                       "fold_mean": float(np.mean([r["accuracy"] for r in ff])) if complete else "",
                       "fold_std_ddof0": float(np.std([r["accuracy"] for r in ff], ddof=0)) if complete else "",
                       "fold_correct": "/".join(str(r["n_correct"]) for r in sorted(ff, key=lambda x: x["fold"])),
                       "fit_failures": sum(not r["fit_valid"] for r in ss), "fit_warnings": warning_count,
                       "max_iter": sum(r["stop_reason"] == "max_iter" for r in ss),
                       "fit_seconds": sum(r["fit_seconds"] for r in dd),
                       "min_covariance": min((r["min_covariance"] for r in dd), default=""),
                       "min_mixture_occupancy": min((r["min_mixture_occupancy"] for r in dd), default=""),
                       "candidate_complete": complete, "model_selection_eligible": eligible, "reason": reason}
                summary.append(row)
                for true in LABELS:
                    actual = [r for r in pp if r["true_label"] == true]
                    predicted = [r for r in pp if r.get("predicted_label") == true]
                    tp = sum(r.get("predicted_label") == true for r in actual)
                    per_class.append({"dimensions": d, "states": s, "mixtures": m, "label": true,
                                      "support": len(actual), "true_positive": tp,
                                      "recall": tp / len(actual) if actual else "",
                                      "precision": tp / len(predicted) if predicted else 0,
                                      "failed": sum(r["status"] != "ok" for r in actual)})
                    for guess in LABELS:
                        confusion.append({"dimensions": d, "states": s, "mixtures": m,
                                          "true_label": true, "predicted_label": guess,
                                          "count": sum(r.get("predicted_label") == guess for r in actual)})
    write_csv(out / "grid_summary.csv", summary, list(summary[0]))
    write_csv(out / "grid_fold_metrics.csv", folds, list(folds[0]))
    write_csv(out / "grid_predictions.csv", pred, ["dimensions", "states", "mixtures", "fold", "sample_id", "speaker_id", "true_label", "T", "status", "error", "predicted_label", "correct", *[f"score_{x}" for x in LABELS]])
    write_csv(out / "grid_fit_status.csv", status, list(status[0]))
    write_csv(out / "grid_diagnostics.csv", [{**r, "state_occupancy": json.dumps(r["state_occupancy"]), "mixture_occupancy": json.dumps(r["mixture_occupancy"])} for r in diag], list(diag[0]))
    write_csv(out / "em_history.csv", history, list(history[0]))
    write_csv(out / "grid_per_class.csv", per_class, list(per_class[0]))
    write_csv(out / "grid_confusion_matrices.csv", confusion, list(confusion[0]))
    ordered = sorted((r for r in summary if r["model_selection_eligible"]),
                     key=lambda r: (-r["n_correct"], r["fold_std_ddof0"], r["free_parameters"], r["dimensions"], r["states"], r["mixtures"]))
    for rank, row in enumerate(ordered, 1):
        row["rank"] = rank
    write_csv(out / "grid_ranking.csv", ordered, list(ordered[0]) if ordered else list(summary[0]))
    # Three comparable heatmaps, including noneligible marks.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, d in zip(axes, cfg["dimensions"]):
        matrix = np.array([[next(r["n_correct"] for r in summary if (r["dimensions"], r["states"], r["mixtures"]) == (d, s, m)) for m in cfg["mixtures"]] for s in cfg["states"]])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=140)
        for i, s in enumerate(cfg["states"]):
            for j, m in enumerate(cfg["mixtures"]):
                row = next(r for r in summary if (r["dimensions"], r["states"], r["mixtures"]) == (d, s, m))
                ax.text(j, i, f'{matrix[i,j]}/140' + ("*" if not row["model_selection_eligible"] else ""), ha="center", va="center", color="white")
        ax.set(title=f"D{d} (* ineligible)", xticks=range(3), xticklabels=cfg["mixtures"], yticks=range(3), yticklabels=cfg["states"], xlabel="Mixtures")
    axes[0].set_ylabel("States")
    fig.tight_layout(); fig.savefig(out / "figures/grid_heatmaps.png", dpi=200); plt.close(fig)
    if not ordered:
        return None
    best = ordered[0]
    selected = {k: best[k] for k in ("dimensions", "states", "mixtures")}
    selected["pipeline"] = cfg["pipeline"]
    selected["em"] = cfg["em"]
    selected["covariance"] = cfg["covariance"]
    selected["initialization"] = "temporal/C0 quantile; deterministic; initial variance floor only"
    selected["labels"] = cfg["labels"]
    best_path = out / "best_config.yaml"
    lock_path = out / "MODEL_SELECTION_LOCK.json"
    if not lock_path.exists():
        best_path.write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
        lock = {"selected": selected, "selected_by_train_cv": True, "test_evaluated": False,
                "retrained_on_full_train": False, "n_correct": best["n_correct"], "n_expected": 140,
                "fold_correct": best["fold_correct"], "fold_std_ddof0": best["fold_std_ddof0"],
                "fit_warnings": best["fit_warnings"], "max_iter": best["max_iter"],
                "criterion": cfg["selection"], "ranking": [{k: r[k] for k in ("dimensions", "states", "mixtures", "n_correct", "fold_std_ddof0", "free_parameters", "rank")} for r in ordered],
                "fingerprint": fingerprint, "source_hashes": source_hashes,
                "fold_manifest_sha256": sha(out / "fold_manifest.csv"),
                "protocol_sha256": sha(out / "protocol.yaml"), "stage02_config_sha256": sha(out / "stage02_config.yaml"),
                "environment": (out / "environment.txt").read_text(encoding="utf-8")}
        write_json(lock_path, lock)
    else:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock["fingerprint"] != fingerprint or lock["selected"]["dimensions"] != best["dimensions"] or lock["selected"]["states"] != best["states"] or lock["selected"]["mixtures"] != best["mixtures"]:
            raise ValueError("existing model-selection lock disagrees with CV")
    # Representative selected-candidate OOF confusion and fold points.
    group = [r for r in pred if (r["dimensions"], r["states"], r["mixtures"]) == tuple(selected[k] for k in ("dimensions", "states", "mixtures"))]
    matrix = np.array([[sum(r["true_label"] == true and r.get("predicted_label") == guess for r in group) for guess in LABELS] for true in LABELS])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=28)
    for i in range(5):
        for j in range(5): ax.text(j, i, str(matrix[i,j]), ha="center", va="center", color="white" if matrix[i,j] > 14 else "black")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=list(LABELS), yticklabels=list(LABELS), xlabel="Predicted", ylabel="True", title=f"Selected CV D{selected['dimensions']}/S{selected['states']}/M{selected['mixtures']}")
    fig.tight_layout(); fig.savefig(out / "figures/selected_oof_confusion.png", dpi=220); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for r in ordered[:8]:
        ff = [f for f in folds if (f["dimensions"],f["states"],f["mixtures"]) == (r["dimensions"],r["states"],r["mixtures"])]
        ax.plot(range(4), [f["n_correct"] for f in sorted(ff,key=lambda x:x["fold"])], marker="o", label=f"{r['dimensions']}/{r['states']}/{r['mixtures']}")
    ax.set(xticks=range(4), xlabel="Speaker fold", ylabel="Correct / 35", title="Top eight eligible candidates")
    ax.legend(ncol=2, fontsize=8);fig.tight_layout();fig.savefig(out / "figures/top_fold_scores.png", dpi=200);plt.close(fig)
    # Fold 0 is fixed in advance, not chosen by its accuracy.
    chosen = [r for r in history if r["fold"] == 0 and (r["dimensions"],r["states"],r["mixtures"]) == tuple(selected[k] for k in ("dimensions","states","mixtures"))]
    fig, ax = plt.subplots(figsize=(8,4))
    for label in LABELS:
        points=[r for r in chosen if r["label"]==label]
        ax.plot([r["iteration"] for r in points],[r["log_likelihood"] for r in points],label=f"/{label}/")
    ax.set(xlabel="EM iteration",ylabel="Raw train log likelihood",title="Selected config, CV fold 0 (21 utterances/class)")
    ax.legend();fig.tight_layout();fig.savefig(out/"figures/selected_cv_em_fold0.png",dpi=200);plt.close(fig)
    return lock


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id", default="final_20261208")
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    out = root / "results/bt3/stage05_06" / args.run_id
    cfg_path = Path(__file__).with_name("protocol.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["pipeline"] == {"region": "full_speech", "scaler": "none", "endpoint": "bt3-stage02-v2"}
    assert len([(d,s,m) for d in cfg["dimensions"] for s in cfg["states"] for m in cfg["mixtures"]]) == 27
    stage2 = root / "results/bt3/stage02" / cfg["stage02_run"]
    feature_cfg = yaml.safe_load((stage2 / "config.yaml").read_text(encoding="utf-8"))
    if feature_cfg["algorithm_version"] != "bt3-stage02-v2": raise ValueError("feature version mismatch")
    fold_path = root / cfg["fold_manifest"]
    fold_rows = read_csv(fold_path)
    manifest = read_csv(root / "configs/vowel_split.csv", "utf-8-sig")
    train = {r["sample_id"]: r for r in manifest if r["official_split"] == "train"}
    test = [r for r in manifest if r["official_split"] == "test"]
    if len(train) != 140 or len(test) != 70 or len(fold_rows) != 140 or Counter(int(r["validation_fold"]) for r in fold_rows) != {i:35 for i in range(4)}:
        raise ValueError("official split/fold count mismatch")
    if set(train) != {r["sample_id"] for r in fold_rows} or {r["speaker_id"] for r in train.values()} & {r["speaker_id"] for r in test}:
        raise ValueError("split IDs/speakers mismatch")
    sources = (Path(__file__), root/"assignments/bt3/stage03/model.py", root/"assignments/bt3/stage02/pipeline.py", root/"assignments/bt3/stage04/pilot.py")
    source_hashes = {p.relative_to(root).as_posix(): sha(p) for p in sources}
    train_hashes = {sid: sha(root/r["path"]) for sid,r in train.items()}
    payload = {"protocol": cfg, "source_hashes": source_hashes, "train_hashes": train_hashes,
               "fold_sha": sha(fold_path), "feature_config_sha": sha(stage2/"config.yaml"),
               "hmmlearn": hmmlearn.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__}
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("cv/jobs", "cv/figures", "retrain", "test"): (out / name).mkdir(parents=True, exist_ok=True)
    marker = out / "cv/fingerprint.txt"
    if marker.exists() and marker.read_text(encoding="utf-8") != fingerprint: raise ValueError("CV run fingerprint mismatch")
    marker.write_text(fingerprint, encoding="utf-8")
    shutil.copyfile(cfg_path, out/"cv/protocol.yaml")
    shutil.copyfile(fold_path, out/"cv/fold_manifest.csv")
    shutil.copyfile(stage2/"config.yaml", out/"cv/stage02_config.yaml")
    write_json(out/"cv/source_hashes.json", source_hashes)
    write_json(out/"cv/train_hashes.json", train_hashes)
    (out/"cv/environment.txt").write_text(f"Python {platform.python_version()}\nNumPy {np.__version__}\nSciPy {scipy.__version__}\nscikit-learn {sklearn.__version__}\nhmmlearn {hmmlearn.__version__}\nOS {platform.platform()}\nworkers 1\nthreads {json.dumps(cfg['thread_limits'])}\n", encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out/"cv/run.log", encoding="utf-8"), logging.StreamHandler()], format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger(__name__)
    jobs=[]; start=time.perf_counter(); fit_jobs=0; reused=0
    for d in cfg["dimensions"]:
        sequences = load_features(root, cfg, feature_cfg, "full_speech", d, fold_rows)
        if len(sequences)!=140 or any(x.shape[1]!=d for x in sequences.values()): raise ValueError("feature dimensionality/coverage")
        for s in cfg["states"]:
            for m in cfg["mixtures"]:
                spec={"dimensions":d,"states":s,"mixtures":m}
                for fold in range(4):
                    name=f"D{d}_S{s}_M{m}_F{fold}"
                    path=out/"cv/jobs"/f"{name}.joblib"
                    if path.exists():
                        data=joblib.load(path)
                        if data.get("fingerprint")!=fingerprint or len(data.get("predictions",[]))!=35 or len(data.get("fit_status",[]))!=5 or len(data.get("models",{}))!=5 or len(data.get("diagnostics",[]))!=5:
                            raise ValueError(f"invalid checkpoint {name}")
                        reused+=1;log.info("reuse %s",name)
                    else:
                        data=job(root,fold_rows,sequences,spec,fold,cfg)
                        data.update(fingerprint=fingerprint,**spec,fold=fold)
                        tmp=path.with_suffix(".tmp")
                        joblib.dump(data,tmp);tmp.replace(path)
                        fit_jobs+=1
                        log.info("fit %s correct=%d/35 valid=%d/5 warning=%d elapsed=%.1fs",name,
                                 sum(r.get("correct")==1 for r in data["predictions"]),
                                 sum(r["fit_valid"] for r in data["fit_status"]),
                                 sum(r["fit_warning"] for r in data["fit_status"]),time.perf_counter()-start)
                    jobs.append(data)
    lock=export(out/"cv",jobs,cfg,fingerprint,source_hashes)
    write_json(out/"cv/timing.json",{"elapsed_seconds":time.perf_counter()-start,"jobs_fit_this_invocation":fit_jobs,"jobs_reused":reused,"total_jobs":len(jobs)})
    log.info("CV completed %d jobs, fit=%d reused=%d, seconds=%.1f",len(jobs),fit_jobs,reused,time.perf_counter()-start)
    if lock is None:
        log.error("no eligible candidate; retrain/test not allowed")
        return 2
    print(out)
    return 0


if __name__ == "__main__": sys.exit(main())

"""Four pipeline × four anchor × four speaker-fold Stage 04 pilot.

Each job checkpoints independently. Reuse is permitted only with the exact
protocol/source/cache fingerprint; incomplete jobs are recalculated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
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
from sklearn.preprocessing import StandardScaler

from assignments.bt3.stage01.analysis import write_csv, write_json
from assignments.bt3.stage02.pipeline import cache_key
from assignments.bt3.stage03.model import fit_class

LABELS="aeiou"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_fingerprint(root: Path, cfg: dict, feature_cfg: dict, fold_path: Path) -> str:
    paths=[Path(__file__),root/"assignments/bt3/stage03/model.py",root/"assignments/bt3/stage02/pipeline.py",fold_path]
    payload={"protocol":cfg,"feature_config":feature_cfg,"files":{p.name:sha(p) for p in paths},"hmmlearn":hmmlearn.__version__,"sklearn":sklearn.__version__}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def load_features(root: Path, cfg: dict, feature_cfg: dict, region: str, dim: int, fold_rows: list[dict]) -> dict[str,np.ndarray]:
    stage2=root/"results/bt3/stage02"/cfg["stage02_run"]
    index={(r["sample_id"],r["region"]):r for r in csv.DictReader((stage2/"cache_index.csv").open(encoding="utf-8"))}
    source={r["sample_id"]:root/r["path"] for r in csv.DictReader((root/"configs/vowel_split.csv").open(encoding="utf-8-sig")) if r["official_split"]=="train"}
    result={}
    for row in fold_rows:
        sid=row["sample_id"]
        item=index[sid,region]
        if cache_key(sha(source[sid]),region,feature_cfg)!=item["key"]:raise ValueError(f"stale cache: {sid}/{region}")
        with np.load(stage2/"cache"/f'{item["key"]}.npz') as z:
            if str(z["sample_id"])!=sid or str(z["region"])!=region:raise ValueError("cache identity mismatch")
            x=z[f"D{dim}"].astype(np.float64)
        if x.shape!=(int(item["frames"]),dim) or not np.isfinite(x).all():raise ValueError("invalid cached sequence")
        result[sid]=x
    return result


def fit_fold(fold_rows: list[dict], sequences: dict[str,np.ndarray], fold: int, spec: dict, scaling: str, cfg: dict) -> dict:
    """Fit one global scaler on fit-fold frames and five class models."""
    fit=[r for r in fold_rows if int(r["validation_fold"])!=fold]
    val=sorted((r for r in fold_rows if int(r["validation_fold"])==fold),key=lambda r:r["sample_id"])
    if len(fit)!=105 or len(val)!=35 or {r["speaker_id"] for r in fit}&{r["speaker_id"] for r in val}:raise ValueError("fold overlap/count")
    scaler=None
    if scaling=="global_standard":
        scaler=StandardScaler().fit(np.vstack([sequences[r["sample_id"]] for r in fit]))
        if not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all():raise ValueError("invalid scaler")
    elif scaling!="none":raise ValueError("unknown scaling")
    def transform(sid: str) -> np.ndarray:
        x=sequences[sid]
        return scaler.transform(x) if scaler is not None else x
    # Initial floor expresses the same raw feature variance under scaling.
    floor=.05/(scaler.scale_**2) if scaler is not None else .05
    em={**cfg["em"],"initial_variance_floor":floor,"covariance_prior":cfg["covariance_prior"],"covariance_weight":cfg["covariance_weight"]}
    models={};diagnostics=[];histories=[];fit_status=[]
    for label in LABELS:
        ids=[r["sample_id"] for r in fit if r["label"]==label]
        seq=[transform(sid) for sid in ids]
        try:
            model,diag=fit_class(seq,spec,em,cfg["seed"])
            models[label]=model
            declines=[float(d) for d in diag["deltas"][1:] if d is not None and d < cfg["warning_delta_total"]]
            warning=bool(declines or diag["stop_reason"]=="max_iter")
            fit_status.append({"label":label,"status":"ok","fit_valid":True,"fit_warning":warning,"eligible":True,"stop_reason":diag["stop_reason"],"error":""})
            diagnostics.append({"label":label,"iterations":diag["iterations"],"stop_reason":diag["stop_reason"],"fit_seconds":diag["fit_seconds"],
                                "min_covariance":diag["min_covariance"],"min_state_occupancy":min(diag["state_occupancy"]),
                                "min_mixture_occupancy":min(min(x) for x in diag["mixture_occupancy"]),"decline_count":len(declines),
                                "largest_decline":min(declines) if declines else 0,"final_train_score":diag["train_score_after_update"]})
            histories.extend({"label":label,"iteration":i,"log_likelihood":v,"delta":diag["deltas"][i-1]} for i,v in enumerate(diag["history"],1))
        except Exception as exc:
            fit_status.append({"label":label,"status":"failed","fit_valid":False,"fit_warning":False,"eligible":False,"stop_reason":"failed","error":f"{type(exc).__name__}: {exc}"})
    predictions=[]
    for r in val:
        item={"sample_id":r["sample_id"],"speaker_id":r["speaker_id"],"true_label":r["label"],"fold":fold,"T":len(sequences[r["sample_id"]]),"status":"failed","error":""}
        if len(models)!=5:
            item["error"]="missing one or more class models"
        else:
            try:
                x=transform(r["sample_id"])
                scores={k:models[k].score(x) for k in LABELS}
                if not np.isfinite(list(scores.values())).all():raise ValueError("nonfinite Forward score")
                predicted=max(LABELS,key=lambda k:scores[k])
                item.update(status="ok",predicted_label=predicted,correct=int(predicted==r["label"]),**{f"score_{k}":v for k,v in scores.items()})
            except Exception as exc:item["error"]=f"{type(exc).__name__}: {exc}"
        predictions.append(item)
    return {"models":models,"scaler":scaler,"scaler_n_samples":int(scaler.n_samples_seen_) if scaler is not None else 0,
            "fit_status":fit_status,"diagnostics":diagnostics,"history":histories,"predictions":predictions,
            "fit_speakers":sorted({r["speaker_id"] for r in fit}),"val_speakers":sorted({r["speaker_id"] for r in val})}


def summarize_and_plot(out: Path, jobs: list[dict], cfg: dict) -> None:
    predictions=[];fit_rows=[];diag_rows=[];history_rows=[];fold_metrics=[];summary=[]
    for job in jobs:
        meta={k:job[k] for k in ("pipeline","region","scaling","anchor","dimensions","mixtures","fold")}
        predictions.extend({**meta,**r} for r in job["predictions"])
        fit_rows.extend({**meta,**r} for r in job["fit_status"])
        diag_rows.extend({**meta,**r} for r in job["diagnostics"])
        history_rows.extend({**meta,**r} for r in job["history"])
        p=job["predictions"]
        fold_metrics.append({**meta,"n_expected":35,"n_success":sum(r["status"]=="ok" for r in p),"n_failed":sum(r["status"]!="ok" for r in p),
                             "n_correct":sum(r.get("correct")==1 for r in p),"accuracy":sum(r.get("correct")==1 for r in p)/35,
                             "fit_warnings":sum(r["fit_warning"] for r in job["fit_status"]),"fit_failures":sum(not r["fit_valid"] for r in job["fit_status"]),
                             "fit_seconds":sum(r["fit_seconds"] for r in job["diagnostics"]),
                             "min_variance":min((r["min_covariance"] for r in job["diagnostics"]),default=""),
                             "min_mixture_occupancy":min((r["min_mixture_occupancy"] for r in job["diagnostics"]),default="")})
    for pipeline in range(4):
        for anchor in range(4):
            fold_group=[r for r in fold_metrics if r["pipeline"]==pipeline and r["anchor"]==anchor]
            pred_group=[r for r in predictions if r["pipeline"]==pipeline and r["anchor"]==anchor]
            complete=len(fold_group)==4 and len(pred_group)==140 and len({r["sample_id"] for r in pred_group})==140 and all(r["n_success"]==35 and r["fit_failures"]==0 for r in fold_group)
            template=fold_group[0] if fold_group else {"region":"","scaling":"","dimensions":"","mixtures":""}
            summary.append({"pipeline":pipeline,"region":template["region"],"scaling":template["scaling"],"anchor":anchor,"dimensions":template["dimensions"],"states":3,"mixtures":template["mixtures"],
                            "status":"complete" if complete else "incomplete","n_expected":140,"n_total":len(pred_group),"n_success":sum(r["status"]=="ok" for r in pred_group),
                            "n_correct":sum(r.get("correct")==1 for r in pred_group),"accuracy":sum(r.get("correct")==1 for r in pred_group)/140 if complete else "",
                            "fold_mean":float(np.mean([r["accuracy"] for r in fold_group])) if complete else "",
                            "fold_std":float(np.std([r["accuracy"] for r in fold_group])) if complete else "",
                            "fit_warnings":sum(r["fit_warnings"] for r in fold_group),"fit_failures":sum(r["fit_failures"] for r in fold_group),
                            "fit_seconds":sum(r["fit_seconds"] for r in fold_group)})
    write_csv(out/"pilot_summary.csv",summary,list(summary[0]))
    write_csv(out/"pilot_fold_metrics.csv",fold_metrics,list(fold_metrics[0]))
    write_csv(out/"pilot_predictions.csv",predictions,["pipeline","region","scaling","anchor","dimensions","mixtures","fold","sample_id","speaker_id","true_label","T","status","error","predicted_label","correct",*[f"score_{k}" for k in LABELS]])
    write_csv(out/"pilot_fit_status.csv",fit_rows,list(fit_rows[0]))
    write_csv(out/"pilot_diagnostics.csv",diag_rows,list(diag_rows[0]))
    write_csv(out/"pilot_em_history.csv",history_rows,list(history_rows[0]))
    # Complete OOF confusion and per-class counts for every candidate.
    class_rows=[];paired=[]
    for row in summary:
        if row["status"]!="complete":continue
        group=[r for r in predictions if r["pipeline"]==row["pipeline"] and r["anchor"]==row["anchor"]]
        for label in LABELS:
            actual=[r for r in group if r["true_label"]==label]
            predicted=[r for r in group if r.get("predicted_label")==label]
            tp=sum(r.get("predicted_label")==label for r in actual)
            class_rows.append({"pipeline":row["pipeline"],"anchor":row["anchor"],"label":label,"support":len(actual),"true_positive":tp,
                               "recall":tp/len(actual),"precision":tp/len(predicted) if predicted else 0,
                               **{f"pred_{k}":sum(r.get("predicted_label")==k for r in actual) for k in LABELS}})
    write_csv(out/"pilot_per_class.csv",class_rows,list(class_rows[0]) if class_rows else ["pipeline","anchor","label"])
    for anchor in range(4):
        by={(r["pipeline"],r["sample_id"]):r for r in predictions if r["anchor"]==anchor}
        for sid in sorted({r["sample_id"] for r in predictions if r["anchor"]==anchor}):
            if all((p,sid) in by for p in range(4)):
                paired.append({"anchor":anchor,"sample_id":sid,"label":by[0,sid]["true_label"],"speaker_id":by[0,sid]["speaker_id"],
                               **{f"P{p}_correct":by[p,sid].get("correct","") for p in range(4)},
                               **{f"P{p}_T":by[p,sid]["T"] for p in range(4)}})
    write_csv(out/"paired_errors.csv",paired,["anchor","sample_id","label","speaker_id",*[f"P{p}_correct" for p in range(4)],*[f"P{p}_T" for p in range(4)]])
    fig,ax=plt.subplots(figsize=(9,4));matrix=np.array([[next((r["n_correct"] for r in summary if r["pipeline"]==p and r["anchor"]==a),0) for a in range(4)] for p in range(4)])
    ax.imshow(matrix,cmap="Blues",vmin=0,vmax=140)
    for p in range(4):
        for a in range(4):ax.text(a,p,f"{matrix[p,a]}/140",ha="center",va="center")
    ax.set(xticks=range(4),xticklabels=["D13/M1","D13/M2","D39/M1","D39/M2"],yticks=range(4),yticklabels=[f"P{i}" for i in range(4)],title="OOF correct counts (train only)")
    fig.tight_layout();fig.savefig(out/"figures/pilot_heatmap.png",dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for p in range(4):
        sub=[r for r in fold_metrics if r["pipeline"]==p]
        ax.scatter([r["anchor"]+p*.16-.24 for r in sub],[r["accuracy"] for r in sub],label=f"P{p}",s=25)
    ax.set(xticks=range(4),xticklabels=["D13/M1","D13/M2","D39/M1","D39/M2"],ylabel="Validation accuracy by fold",ylim=(0,1.02),title="Four speaker folds per candidate")
    ax.legend();fig.tight_layout();fig.savefig(out/"figures/fold_scores.png",dpi=220);plt.close(fig)
    pipeline_rows=[]
    for p in range(4):
        items=[r for r in summary if r["pipeline"]==p]
        pipeline_rows.append({"pipeline":p,"status":"complete" if all(r["status"]=="complete" for r in items) else "incomplete",
                              "mean_anchor_accuracy":float(np.mean([r["accuracy"] for r in items])) if all(r["status"]=="complete" for r in items) else "",
                              "fit_warnings":sum(r["fit_warnings"] for r in items),"fold_std_mean":float(np.mean([r["fold_std"] for r in items])) if all(r["status"]=="complete" for r in items) else ""})
    write_csv(out/"pipeline_ranking.csv",pipeline_rows,list(pipeline_rows[0]))


def main(argv: list[str] | None=None) -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[3]);p.add_argument("--run-id",default="pilot_20261208")
    args=p.parse_args(argv);root=args.project_root.resolve();out=root/"results/bt3/stage04"/args.run_id
    cfg_path=Path(__file__).with_name("protocol.yaml");cfg=yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    stage2=root/"results/bt3/stage02"/cfg["stage02_run"]
    feature_cfg=yaml.safe_load((stage2/"config.yaml").read_text(encoding="utf-8"))
    if feature_cfg["algorithm_version"]!="bt3-stage02-v2":raise ValueError("wrong feature version")
    fold_path=root/cfg["fold_manifest"]
    fold_rows=list(csv.DictReader(fold_path.open(encoding="utf-8")))
    if len(fold_rows)!=140 or Counter(int(r["validation_fold"]) for r in fold_rows)!={i:35 for i in range(4)}:raise ValueError("invalid fixed fold manifest")
    fingerprint=protocol_fingerprint(root,cfg,feature_cfg,fold_path)
    out.mkdir(parents=True,exist_ok=True);(out/"jobs").mkdir(exist_ok=True);(out/"figures").mkdir(exist_ok=True)
    marker=out/"fingerprint.txt"
    if marker.exists() and marker.read_text()!=fingerprint:raise ValueError("existing run fingerprint differs; choose a new run-id")
    marker.write_text(fingerprint)
    shutil.copyfile(cfg_path,out/"protocol.yaml");shutil.copyfile(fold_path,out/"fold_manifest.csv")
    (out/"environment.txt").write_text(f"Python {platform.python_version()}\nNumPy {np.__version__}\nSciPy {scipy.__version__}\nscikit-learn {sklearn.__version__}\nhmmlearn {hmmlearn.__version__}\nfingerprint {fingerprint}\n",encoding="utf-8")
    logging.basicConfig(level=logging.INFO,handlers=[logging.FileHandler(out/"run.log",encoding="utf-8"),logging.StreamHandler()],format="%(asctime)s %(levelname)s %(message)s")
    log=logging.getLogger(__name__)
    jobs=[];start=time.perf_counter()
    for pipeline,(region,scaling) in enumerate((("full_speech","none"),("stable_third","none"),("full_speech","global_standard"),("stable_third","global_standard"))):
        for anchor,spec in enumerate(cfg["anchors"]):
            sequences=load_features(root,cfg,feature_cfg,region,spec["dimensions"],fold_rows)
            for fold in range(4):
                job_id=f"P{pipeline}_A{anchor}_F{fold}";path=out/"jobs"/f"{job_id}.joblib"
                if path.exists():
                    data=joblib.load(path)
                    if data.get("fingerprint")!=fingerprint or len(data["predictions"])!=35:raise ValueError(f"incomplete/mismatched checkpoint {job_id}")
                    log.info("reuse %s",job_id)
                else:
                    data=fit_fold(fold_rows,sequences,fold,spec,scaling,cfg)
                    data.update(fingerprint=fingerprint,pipeline=pipeline,region=region,scaling=scaling,anchor=anchor,dimensions=spec["dimensions"],mixtures=spec["mixtures"],fold=fold)
                    tmp=path.with_suffix(".tmp")
                    joblib.dump(data,tmp);tmp.replace(path)
                    log.info("%s: %d/35, warnings=%d, fit_errors=%d, elapsed=%.1fs",job_id,sum(r.get("correct")==1 for r in data["predictions"]),sum(r["fit_warning"] for r in data["fit_status"]),sum(not r["fit_valid"] for r in data["fit_status"]),time.perf_counter()-start)
                jobs.append(data)
    summarize_and_plot(out,jobs,cfg)
    log.info("completed 64 jobs in %.1fs",time.perf_counter()-start)
    print(out)
    return 0


if __name__=="__main__":sys.exit(main())

"""Train fold-0 five-class baseline and a separate larger-config smoke test."""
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
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy, sklearn, hmmlearn, yaml

from assignments.bt3.stage01.analysis import read_pcm, write_csv, write_json
from assignments.bt3.stage02.pipeline import cache_key
from .model import fit_class

LABELS="aeiou"


def folds(manifest: list[dict], seed: int) -> list[dict]:
    """Partition sorted train speaker IDs into four deterministic groups of seven."""
    train=[r for r in manifest if r["official_split"]=="train"]
    speakers=np.array(sorted({r["speaker_id"] for r in train}))
    if len(speakers)!=28 or len(train)!=140:raise ValueError("train manifest is not 28 speakers/140 WAV")
    np.random.default_rng(seed).shuffle(speakers)
    mapping={str(s):i//7 for i,s in enumerate(speakers)}
    return [{"sample_id":r["sample_id"],"speaker_id":r["speaker_id"],"label":r["label"],"validation_fold":mapping[r["speaker_id"]]} for r in train]


def figure_history(rows: list[dict], dest: Path, title: str) -> None:
    fig,ax=plt.subplots(figsize=(8,4.5))
    for label in LABELS:
        points=[r for r in rows if r["label"]==label]
        ax.plot([r["iteration"] for r in points],[r["log_likelihood"] for r in points],label=f"/{label}/")
    ax.set(xlabel="EM iteration",ylabel="Train log-likelihood (pre-update E step)",title=title)
    ax.legend();fig.tight_layout();fig.savefig(dest,dpi=220);plt.close(fig)


def figure_confusion(matrix: np.ndarray, dest: Path) -> None:
    fig,ax=plt.subplots(figsize=(5,4));ax.imshow(matrix,cmap="Blues")
    for i in range(5):
        for j in range(5):ax.text(j,i,int(matrix[i,j]),ha="center",va="center")
    ax.set(xticks=range(5),yticks=range(5),xticklabels=list(LABELS),yticklabels=list(LABELS),xlabel="Predicted",ylabel="True",title="Fold 0 validation confusion")
    fig.tight_layout();fig.savefig(dest,dpi=220);plt.close(fig)


def figure_viterbi(path: Path, feature: dict, states: np.ndarray, dest: Path, title: str) -> None:
    samples,sr,_,_=read_pcm(path)
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    axes[0].plot(np.arange(len(samples))/sr,samples[:,0],lw=.5);axes[0].set_ylabel("Amplitude")
    axes[1].imshow(feature["D13"].T,origin="lower",aspect="auto",extent=[feature["times"][0],feature["times"][-1],0,13]);axes[1].set_ylabel("MFCC index")
    axes[2].step(feature["times"],states,where="mid");axes[2].set(xlabel="Time in source WAV (s)",ylabel="Hidden state")
    axes[2].set_yticks(sorted(set(states.tolist())))
    fig.suptitle(title);fig.tight_layout();fig.savefig(dest,dpi=220);plt.close(fig)


def main(argv: list[str] | None=None) -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument("--fold",type=int,default=0)
    p.add_argument("--run-id",default=None)
    args=p.parse_args(argv)
    if args.fold!=0:raise ValueError("Stage03 runs fixed fold 0 only")
    root=args.project_root.resolve();cfg_path=Path(__file__).with_name("config.yaml")
    cfg=yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    stage2=root/"results/bt3/stage02"/cfg["stage02_run"]
    feature_cfg=yaml.safe_load((stage2/"config.yaml").read_text(encoding="utf-8"))
    if feature_cfg["algorithm_version"]!="bt3-stage02-v2":raise ValueError("expected Stage02 v2 cache")
    run_id=args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out=root/"results/bt3/stage03"/run_id
    out.mkdir(parents=True,exist_ok=False);(out/"figures").mkdir();(out/"models").mkdir()
    logging.basicConfig(level=logging.INFO,handlers=[logging.FileHandler(out/"run.log",encoding="utf-8"),logging.StreamHandler()],format="%(asctime)s %(levelname)s %(message)s")
    log=logging.getLogger(__name__)
    shutil.copyfile(cfg_path,out/"config.yaml");shutil.copyfile(stage2/"config.yaml",out/"stage02_config.yaml");shutil.copyfile(root/"configs/vowel_split.csv",out/"split_manifest.csv")
    source_hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name("model.py"),root/"assignments/bt3/stage02/pipeline.py")}
    write_json(out/"source_hashes.json",source_hashes)
    (out/"environment.txt").write_text(f"Python {platform.python_version()}\nNumPy {np.__version__}\nSciPy {scipy.__version__}\nscikit-learn {sklearn.__version__}\nhmmlearn {hmmlearn.__version__}\nCPU process, 1 training job\n",encoding="utf-8")
    manifest=list(csv.DictReader((root/"configs/vowel_split.csv").open(encoding="utf-8-sig")))
    frows=folds(manifest,cfg["seed"])
    write_csv(out/"fold_manifest.csv",frows,["sample_id","speaker_id","label","validation_fold"])
    index={(r["sample_id"],r["region"]):r for r in csv.DictReader((stage2/"cache_index.csv").open(encoding="utf-8"))}
    paths={r["sample_id"]:root/r["path"] for r in manifest if r["official_split"]=="train"}
    def load(sid: str, dim: int) -> dict:
        row=index[sid,cfg["region"]]
        source_sha=hashlib.sha256(paths[sid].read_bytes()).hexdigest()
        if cache_key(source_sha,cfg["region"],feature_cfg)!=row["key"]:raise ValueError(f"stale cache: {sid}")
        with np.load(stage2/"cache"/f'{row["key"]}.npz') as data:
            result={k:data[k].copy() for k in (f"D{dim}","D13","times")}
            if str(data["sample_id"])!=sid or str(data["region"])!=cfg["region"]:raise ValueError("cache identity mismatch")
        if result[f"D{dim}"].shape!=(int(row["frames"]),dim) or not np.isfinite(result[f"D{dim}"]).all():raise ValueError("invalid feature shape/values")
        return result
    fit=[r for r in frows if r["validation_fold"]!=args.fold]
    val=sorted([r for r in frows if r["validation_fold"]==args.fold],key=lambda r:r["sample_id"])
    if len(fit)!=105 or len(val)!=35 or {r["speaker_id"] for r in fit}&{r["speaker_id"] for r in val}:raise ValueError("fold separation invalid")
    selected=np.random.default_rng(cfg["seed"]).choice([r["sample_id"] for r in val],size=5,replace=False).tolist()
    write_csv(out/"viterbi_selection.csv",[{"sample_id":s} for s in selected],["sample_id"])
    all_status=[]; all_history=[]; diagnostics=[]; timing=[]
    baseline_models={};start_all=time.perf_counter()
    for experiment in ("baseline","large_smoke"):
        spec=cfg[experiment];dim=spec["dimensions"]
        models={}
        for label in LABELS:
            ids=[r["sample_id"] for r in fit if r["label"]==label]
            sequences=[load(s,dim)[f"D{dim}"].astype(np.float64) for s in ids]
            try:
                model,diag=fit_class(sequences,spec,cfg["em"],cfg["seed"])
                models[label]=model
                status="ok";reason=""
                diagnostics.append({"experiment":experiment,"label":label,**{k:v for k,v in diag.items() if k not in ("history","deltas","state_occupancy","mixture_occupancy")},"state_occupancy":json.dumps(diag["state_occupancy"]),"mixture_occupancy":json.dumps(diag["mixture_occupancy"])})
                for i,(score,delta) in enumerate(zip(diag["history"],diag["deltas"]),1):
                    all_history.append({"experiment":experiment,"fold":0,"label":label,"seed":cfg["seed"],"iteration":i,"log_likelihood":score,"delta":delta})
                timing.append({"experiment":experiment,"label":label,"seconds":diag["fit_seconds"],"iterations":diag["iterations"]})
                log.info("%s /%s/: iter=%d stop=%s seconds=%.2f",experiment,label,diag["iterations"],diag["stop_reason"],diag["fit_seconds"])
            except Exception as exc:
                status="failed";reason=f"{type(exc).__name__}: {exc}";log.exception("%s /%s/ failed",experiment,label)
            all_status.append({"experiment":experiment,"label":label,"status":status,"reason":reason,"fit_sequences":len(ids),"fit_frames":sum(len(s) for s in sequences)})
        if len(models)==5:
            joblib.dump({"models":models,"labels":LABELS,"spec":spec,"region":cfg["region"],"seed":cfg["seed"],
                         "feature_config":feature_cfg,"fold":0,"hmmlearn_version":hmmlearn.__version__,"source_hashes":source_hashes},out/"models"/f"{experiment}.joblib")
            if experiment=="baseline":baseline_models=models
            figure_history([r for r in all_history if r["experiment"]==experiment],out/"figures"/f"em_{experiment}.png",f"{experiment}: fold 0 train EM")
    predictions=[]; paths_out=[]
    if len(baseline_models)==5:
        reloaded=joblib.load(out/"models/baseline.joblib")["models"]
        for r in val:
            sid=r["sample_id"]
            pred={"sample_id":sid,"speaker_id":r["speaker_id"],"true_label":r["label"],"status":"error","error":"","T":""}
            try:
                feat=load(sid,13);x=feat["D13"].astype(np.float64)
                scores={label:baseline_models[label].score(x) for label in LABELS}
                if not np.isfinite(list(scores.values())).all():raise ValueError("nonfinite Forward score")
                chosen=max(LABELS,key=lambda label:scores[label]);pred.update(predicted_label=chosen,correct=int(chosen==r["label"]),status="ok",T=len(x),**{f"score_{k}":v for k,v in scores.items()})
                if sid in selected:
                    path_score,states=baseline_models[chosen].decode(x,algorithm="viterbi")
                    if len(states)!=len(x) or np.any(np.diff(states)<0) or np.any(np.diff(states)>1):raise ValueError("invalid Viterbi path")
                    loaded_path=reloaded[chosen].decode(x,algorithm="viterbi")[1]
                    if not np.array_equal(states,loaded_path):raise ValueError("save/load Viterbi mismatch")
                    paths_out.append({"sample_id":sid,"predicted_label":chosen,"viterbi_log_score":path_score,"states":json.dumps(states.tolist())})
                    figure_viterbi(paths[sid],feat,states,out/"figures"/f"viterbi_{sid.replace('/','_')}.png",f"{sid} true={r['label']} predicted={chosen}")
                if not all(np.isclose(scores[k],reloaded[k].score(x),atol=1e-5) for k in LABELS):raise ValueError("save/load score mismatch")
            except Exception as exc:pred["error"]=f"{type(exc).__name__}: {exc}";log.exception("validation %s failed",sid)
            predictions.append(pred)
    cols=["sample_id","speaker_id","true_label","predicted_label","correct","status","error","T",*[f"score_{k}" for k in LABELS]]
    write_csv(out/"predictions.csv",predictions,cols)
    write_csv(out/"fit_status.csv",all_status,["experiment","label","status","reason","fit_sequences","fit_frames"])
    write_csv(out/"em_history.csv",all_history,["experiment","fold","label","seed","iteration","log_likelihood","delta"])
    write_csv(out/"diagnostics.csv",diagnostics,["experiment","label","iterations","stop_reason","fit_seconds","train_score_after_update","joined_score","state_occupancy","mixture_occupancy","min_covariance","min_mixture_weight","min_allowed_transition"])
    write_csv(out/"timing.csv",timing,["experiment","label","seconds","iterations"])
    write_csv(out/"viterbi_paths.csv",paths_out,["sample_id","predicted_label","viterbi_log_score","states"])
    matrix=np.zeros((5,5),dtype=int)
    for r in predictions:
        if r["status"]=="ok":matrix[LABELS.index(r["true_label"]),LABELS.index(r["predicted_label"])]+=1
    write_csv(out/"confusion_matrix.csv",[{"true_label":label,**{f"pred_{k}":int(matrix[i,j]) for j,k in enumerate(LABELS)}} for i,label in enumerate(LABELS)],["true_label",*[f"pred_{k}" for k in LABELS]])
    figure_confusion(matrix,out/"figures/confusion_matrix.png")
    metrics={"fold":0,"n_expected":35,"n_total":len(predictions),"n_success":sum(r["status"]=="ok" for r in predictions),"n_failed":sum(r["status"]!="ok" for r in predictions),
             "n_correct":sum(r.get("correct")==1 for r in predictions),"accuracy":sum(r.get("correct")==1 for r in predictions)/35,
             "failure_policy":"all 35 validation WAV remain in denominator; failed predictions count incorrect",
             "per_class_recall":{label:int(matrix[i,i])/7 for i,label in enumerate(LABELS)},"elapsed_seconds":time.perf_counter()-start_all}
    write_json(out/"metrics.json",metrics)
    log.info("fold0 correct=%d/35; total_seconds=%.2f",metrics["n_correct"],metrics["elapsed_seconds"])
    print(out)
    return 0 if len(baseline_models)==5 and len(predictions)==35 and metrics["n_failed"]==0 else 2


if __name__=="__main__":sys.exit(main())

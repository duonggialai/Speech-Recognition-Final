"""Verify the CV lock, retrain five fresh models, then evaluate the locked test."""
from __future__ import annotations

import argparse
import csv
from functools import cmp_to_key
import hashlib
import json
import logging
import platform
import sys
import time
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
from assignments.bt3.stage05_06.evaluate import run as evaluate
from assignments.bt3.stage05_06.run_cv import LABELS, free_parameters, sha


def rows(path: Path, encoding: str="utf-8") -> list[dict]:
    with path.open(encoding=encoding, newline="") as file:
        return list(csv.DictReader(file))


def verify_cv(root: Path, out: Path, lock: dict) -> dict:
    cv=out/"cv"
    cfg=yaml.safe_load((cv/"protocol.yaml").read_text(encoding="utf-8"))
    summary=rows(cv/"grid_summary.csv")
    fold=rows(cv/"grid_fold_metrics.csv")
    pred=rows(cv/"grid_predictions.csv")
    fit=rows(cv/"grid_fit_status.csv")
    if len(summary)!=27 or len(fold)!=108 or len(pred)!=3780 or len(fit)!=540:
        raise ValueError("CV output coverage")
    manifest=rows(cv/"fold_manifest.csv")
    if len(manifest)!=140 or len({r["sample_id"] for r in manifest})!=140:
        raise ValueError("fold manifest invalid")
    for f in range(4):
        val=[r for r in manifest if int(r["validation_fold"])==f]
        train=[r for r in manifest if int(r["validation_fold"])!=f]
        if len(val)!=35 or len(train)!=105 or {r["speaker_id"] for r in val}&{r["speaker_id"] for r in train}:
            raise ValueError("fold speaker overlap")
    for row in summary:
        d,s,m=(int(row[k]) for k in ("dimensions","states","mixtures"))
        group=[r for r in pred if (int(r["dimensions"]),int(r["states"]),int(r["mixtures"]))==(d,s,m)]
        if len(group)!=140 or {r["sample_id"] for r in group}!={r["sample_id"] for r in manifest}:
            raise ValueError("candidate OOF identity")
        correct=sum(int(r["correct"]) for r in group if r["status"]=="ok")
        if correct!=int(row["n_correct"]) or int(row["free_parameters"])!=free_parameters(d,s,m):
            raise ValueError("candidate metric/parameter mismatch")
        ff=[r for r in fold if (int(r["dimensions"]),int(r["states"]),int(r["mixtures"]))==(d,s,m)]
        if len(ff)!=4 or sum(int(r["n_correct"]) for r in ff)!=correct:
            raise ValueError("fold metric mismatch")
        if row["candidate_complete"]=="True" and (any(r["status"]!="ok" or any(r[f"score_{k}"]=="" for k in LABELS) for r in group)):
            raise ValueError("complete candidate has missing scores")
        if row["candidate_complete"]=="True":
            std=float(np.std([int(r["n_correct"])/35 for r in ff],ddof=0))
            if not np.isclose(std,float(row["fold_std_ddof0"]),atol=1e-12):
                raise ValueError("fold std mismatch")
    eligible=sorted((r for r in summary if r["model_selection_eligible"]=="True"),
                    key=lambda r:(-int(r["n_correct"]),float(r["fold_std_ddof0"]),int(r["free_parameters"]),int(r["dimensions"]),int(r["states"]),int(r["mixtures"])))
    if not eligible:
        raise ValueError("no eligible candidate")
    tolerance=float(cfg["selection"]["float_tolerance"])
    def compare(a: dict,b: dict) -> int:
        if int(a["n_correct"])!=int(b["n_correct"]):
            return -1 if int(a["n_correct"])>int(b["n_correct"]) else 1
        delta=float(a["fold_std_ddof0"])-float(b["fold_std_ddof0"])
        if abs(delta)>tolerance:
            return -1 if delta<0 else 1
        ka=(int(a["free_parameters"]),int(a["dimensions"]),int(a["states"]),int(a["mixtures"]))
        kb=(int(b["free_parameters"]),int(b["dimensions"]),int(b["states"]),int(b["mixtures"]))
        return -1 if ka<kb else (1 if ka>kb else 0)
    tolerant_order=sorted(eligible,key=cmp_to_key(compare))
    best=eligible[0]
    selected=lock["selected"]
    if tuple(selected[k] for k in ("dimensions","states","mixtures"))!=tuple(int(best[k]) for k in ("dimensions","states","mixtures")):
        raise ValueError("lock does not match recomputed ranking")
    if tuple(selected[k] for k in ("dimensions","states","mixtures"))!=tuple(int(tolerant_order[0][k]) for k in ("dimensions","states","mixtures")):
        raise ValueError("lock does not match tolerance-aware tie-break")
    if lock["test_evaluated"] or lock["retrained_on_full_train"] or not lock["selected_by_train_cv"]:
        raise ValueError("lock temporal flags invalid")
    if lock["fold_manifest_sha256"]!=sha(cv/"fold_manifest.csv") or lock["protocol_sha256"]!=sha(cv/"protocol.yaml"):
        raise ValueError("lock hashes invalid")
    for relative,digest in lock["source_hashes"].items():
        if sha(root/relative)!=digest:
            raise ValueError(f"CV source changed after lock: {relative}")
    split={r["sample_id"]:r for r in rows(root/"configs/vowel_split.csv","utf-8-sig") if r["official_split"]=="train"}
    train_hashes=json.loads((cv/"train_hashes.json").read_text(encoding="utf-8"))
    if len(split)!=140 or set(split)!=set(train_hashes):
        raise ValueError("CV train hash inventory invalid")
    for sid,digest in train_hashes.items():
        if sha(root/split[sid]["path"])!=digest:
            raise ValueError(f"train WAV changed after CV: {sid}")
    # Inspect all saved systems, including large D26/S4-5/M3 combinations.
    checked_models=0
    for d in cfg["dimensions"]:
        for s in cfg["states"]:
            for m in cfg["mixtures"]:
                for f in range(4):
                    checkpoint=joblib.load(cv/"jobs"/f"D{d}_S{s}_M{m}_F{f}.joblib")
                    if checkpoint["fingerprint"]!=lock["fingerprint"] or len(checkpoint["predictions"])!=35:
                        raise ValueError("CV checkpoint fingerprint/coverage")
                    if len(checkpoint["models"])!=5 or len(checkpoint["fit_status"])!=5:
                        raise ValueError("CV model count")
                    for model in checkpoint["models"].values():
                        if model.means_.shape!=(s,m,d) or model.covars_.shape!=(s,m,d) or model.weights_.shape!=(s,m):
                            raise ValueError("CV model parameter shape")
                        allowed=np.eye(s,dtype=bool)|np.eye(s,k=1,dtype=bool)
                        if np.any(model.transmat_[~allowed]!=0) or not np.isfinite(model.covars_).all() or np.min(model.covars_)<=0:
                            raise ValueError("CV model topology/numeric validity")
                        if not np.all(model.covars_prior==-1.5) or not np.all(model.covars_weight==0) or not np.all(model.means_weight==0):
                            raise ValueError("CV model covariance policy differs from lock")
                        checked_models+=1
    # Check cached D26/D39 blocks against static and delta arrays, without recomputing features.
    stage2=root/"results/bt3/stage02"/cfg["stage02_run"]
    index={(r["sample_id"],r["region"]):r for r in rows(stage2/"cache_index.csv")}
    checked_blocks=0
    for row in manifest:
        item=index[row["sample_id"],"full_speech"]
        with np.load(stage2/"cache"/f'{item["key"]}.npz') as z:
            if not np.array_equal(z["D13"],z["static"]) or not np.array_equal(z["D26"],np.column_stack((z["static"],z["delta"]))) or not np.array_equal(z["D39"],np.column_stack((z["static"],z["delta"],z["delta2"]))):
                raise ValueError("cached feature blocks invalid")
            checked_blocks+=1
    # Round-trip the selected four job checkpoints against the saved OOF scores.
    feature_cfg=yaml.safe_load((cv/"stage02_config.yaml").read_text(encoding="utf-8"))
    seq=load_features(root,cfg,feature_cfg,"full_speech",selected["dimensions"],manifest)
    roundtrip=0
    for f in range(4):
        job=joblib.load(cv/"jobs"/f'D{selected["dimensions"]}_S{selected["states"]}_M{selected["mixtures"]}_F{f}.joblib')
        if job["fingerprint"]!=lock["fingerprint"] or len(job["models"])!=5:
            raise ValueError("selected checkpoint invalid")
        for r in pred:
            if (int(r["dimensions"]),int(r["states"]),int(r["mixtures"]),int(r["fold"]))!=(*[selected[k] for k in ("dimensions","states","mixtures")],f):
                continue
            x=seq[r["sample_id"]]
            for label in LABELS:
                if not np.isclose(job["models"][label].score(x),float(r[f"score_{label}"]),rtol=1e-10,atol=1e-8):
                    raise ValueError("selected OOF score reload mismatch")
                roundtrip+=1
    evidence={"summary_rows":27,"fold_rows":108,"oof_rows":3780,"fit_rows":540,"models_checked":checked_models,
              "feature_blocks_checked":checked_blocks,"selected":{k:selected[k] for k in ("dimensions","states","mixtures")},
              "selected_roundtrip_scores":roundtrip,"speaker_overlap":0,"result":"passed"}
    write_json(cv/"verification.json",evidence)
    return evidence


def retrain(root: Path, out: Path, lock: dict) -> tuple[dict, str]:
    cv=out/"cv";dest=out/"retrain";dest.mkdir(parents=True,exist_ok=True)
    lock_hash=sha(cv/"MODEL_SELECTION_LOCK.json")
    bundle_path=dest/"final_bundle.joblib"
    if bundle_path.exists():
        bundle=joblib.load(bundle_path)
        if bundle["lock_sha256"]!=lock_hash or bundle["selected"]!=lock["selected"] or set(bundle["models"])!=set(LABELS):
            raise ValueError("existing retrain bundle mismatch")
        return bundle,sha(bundle_path)
    cfg=yaml.safe_load((cv/"protocol.yaml").read_text(encoding="utf-8"))
    feature_cfg=yaml.safe_load((cv/"stage02_config.yaml").read_text(encoding="utf-8"))
    fold=rows(cv/"fold_manifest.csv")
    selected=lock["selected"]
    spec={k:selected[k] for k in ("dimensions","states","mixtures")}
    seq=load_features(root,cfg,feature_cfg,"full_speech",spec["dimensions"],fold)
    em={**cfg["em"],"covariance_prior":cfg["covariance"]["prior"],"covariance_weight":cfg["covariance"]["weight"]}
    logging.basicConfig(level=logging.INFO,handlers=[logging.FileHandler(dest/"run.log",encoding="utf-8"),logging.StreamHandler()],format="%(asctime)s %(levelname)s %(message)s")
    log=logging.getLogger(__name__)
    models={};statuses=[];diagnostics=[];histories=[];start=time.perf_counter()
    for label in LABELS:
        ids=[r["sample_id"] for r in fold if r["label"]==label]
        if len(ids)!=28: raise ValueError("full train class count")
        sequences=[seq[sid] for sid in ids]
        try:
            model,diag=fit_class(sequences,spec,em,cfg["seed"])
            deltas=[x for x in diag["deltas"][1:] if x is not None]
            declines=[x for x in deltas if x<cfg["warning_delta_total"]]
            warning=bool(declines or diag["stop_reason"]=="max_iter")
            statuses.append({"label":label,"fit_valid":True,"fit_warning":warning,"stop_reason":diag["stop_reason"],
                             "n_sequences":28,"n_frames":sum(map(len,sequences)),"error":""})
            diagnostics.append({"label":label,"iterations":diag["iterations"],"stop_reason":diag["stop_reason"],
                                "fit_seconds":diag["fit_seconds"],"final_train_score":diag["train_score_after_update"],
                                "min_covariance":diag["min_covariance"],"min_mixture_weight":diag["min_mixture_weight"],
                                "state_occupancy":json.dumps(diag["state_occupancy"]),
                                "mixture_occupancy":json.dumps(diag["mixture_occupancy"]),
                                "min_delta_total":min(deltas) if deltas else "","decline_count":len(declines),
                                "tiny_decline_count":sum(x<0 for x in deltas)})
            histories.extend({"label":label,"iteration":i,"log_likelihood":v,"delta_total":diag["deltas"][i-1]}
                             for i,v in enumerate(diag["history"],1))
            models[label]=model
            log.info("retrain /%s/ iterations=%d stop=%s warning=%s seconds=%.2f",label,diag["iterations"],diag["stop_reason"],warning,diag["fit_seconds"])
            fig,ax=plt.subplots(figsize=(7,4))
            ax.plot(range(1,len(diag["history"])+1),diag["history"],marker=".",markersize=3)
            ax.set(xlabel="EM iteration",ylabel="Raw train log likelihood",title=f"Final retrain /{label}/ | 28 utterances | D{spec['dimensions']}/S{spec['states']}/M{spec['mixtures']}")
            fig.tight_layout();(dest/"figures").mkdir(exist_ok=True);fig.savefig(dest/"figures"/f"em_final_{label}.png",dpi=200);plt.close(fig)
        except Exception as exc:
            statuses.append({"label":label,"fit_valid":False,"fit_warning":False,"stop_reason":"failed","n_sequences":28,
                             "n_frames":sum(map(len,sequences)),"error":f"{type(exc).__name__}: {exc}"})
            log.exception("retrain /%s/ failed",label)
    write_csv(dest/"fit_status.csv",statuses,list(statuses[0]))
    write_csv(dest/"diagnostics.csv",diagnostics,list(diagnostics[0]) if diagnostics else ["label"])
    write_csv(dest/"em_history.csv",histories,list(histories[0]) if histories else ["label"])
    write_json(dest/"timing.json",{"elapsed_seconds":time.perf_counter()-start,"fit_calls":len(statuses),"workers":1})
    if len(models)!=5 or any(d["decline_count"] for d in diagnostics):
        raise ValueError("final retrain invalid or significant neutral likelihood decrease; test blocked")
    source_paths=(Path(__file__),Path(__file__).with_name("inference.py"),root/"assignments/bt3/stage03/model.py",root/"assignments/bt3/stage02/pipeline.py")
    source_hashes={p.relative_to(root).as_posix():sha(p) for p in source_paths}
    bundle={"models":models,"labels":LABELS,"selected":selected,"feature_config":feature_cfg,
            "lock_sha256":lock_hash,"source_hashes":source_hashes,"train_hashes":json.loads((cv/"train_hashes.json").read_text(encoding="utf-8")),
            "fold_manifest_sha256":sha(cv/"fold_manifest.csv"),"protocol_sha256":sha(cv/"protocol.yaml"),
            "environment":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"hmmlearn":hmmlearn.__version__}}
    temp=bundle_path.with_suffix(".tmp")
    joblib.dump(bundle,temp);temp.replace(bundle_path)
    reloaded=joblib.load(bundle_path)
    chosen=np.random.default_rng(cfg["seed"]).choice(sorted(r["sample_id"] for r in fold),size=5,replace=False).tolist()
    check=[]
    for sid in chosen:
        x=seq[sid]
        before={label:models[label].score(x) for label in LABELS}
        after={label:reloaded["models"][label].score(x) for label in LABELS}
        if not np.allclose(list(before.values()),list(after.values()),rtol=1e-10,atol=1e-8):
            raise ValueError("retrain bundle score reload mismatch")
        p=max(LABELS,key=lambda label:before[label])
        score_a,path_a=models[p].decode(x,algorithm="viterbi")
        score_b,path_b=reloaded["models"][p].decode(x,algorithm="viterbi")
        if not np.array_equal(path_a,path_b) or not np.isclose(score_a,score_b):
            raise ValueError("retrain bundle path reload mismatch")
        check.append({"sample_id":sid,"T":len(x),"predicted_label":p,"score_max_abs_diff":max(abs(before[k]-after[k]) for k in LABELS),"path_equal":True})
    write_json(dest/"verification.json",{"train_smoke_seed":cfg["seed"],"train_samples_checked":check,"scores_checked":25,"paths_checked":5,"lock_sha256":lock_hash,"bundle_sha256":sha(bundle_path),"result":"passed"})
    return reloaded,sha(bundle_path)


def main(argv: list[str] | None=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id",default="final_20261208")
    args=parser.parse_args();root=args.project_root.resolve();out=root/"results/bt3/stage05_06"/args.run_id
    lock_path=out/"cv/MODEL_SELECTION_LOCK.json"
    if not lock_path.exists(): raise ValueError("CV lock missing; no test allowed")
    lock=json.loads(lock_path.read_text(encoding="utf-8"))
    cv_evidence=verify_cv(root,out,lock)
    bundle,bundle_hash=retrain(root,out,lock)
    if sha(lock_path)!=bundle["lock_sha256"]: raise ValueError("lock changed during retrain")
    metrics=evaluate(root,out)
    complete=metrics["n_total"]==70 and metrics["n_failed"]==0 and metrics["viterbi_success"]==5
    manifest={"run_id":args.run_id,"status":"complete" if complete else "incomplete",
              "selected":lock["selected"],"cv":{"verification":cv_evidence,"n_correct":lock["n_correct"],"n_expected":140},
              "retrained_on_full_train":True,"retrain_fit_calls":5,"test_evaluated":True,
              "test":{"n_correct":metrics["n_correct"],"n_expected":70,"n_failed":metrics["n_failed"],"viterbi_success":metrics["viterbi_success"]},
              "model_selection_lock_sha256":sha(lock_path),"bundle_sha256":bundle_hash,
              "test_manifest_sha256":sha(root/"configs/vowel_split.csv"),
              "final_source_hashes":{p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name("evaluate.py"),Path(__file__).with_name("inference.py"))},
              "artifacts":{"cv":"cv/","retrain":"retrain/","test":"test/"}}
    write_json(out/"FINAL_RUN_MANIFEST.json",manifest)
    print(json.dumps({"selected":{k:lock["selected"][k] for k in ("dimensions","states","mixtures")},
                      "cv_correct":lock["n_correct"],"test_correct":metrics["n_correct"],"complete":complete},indent=2))
    return 0 if complete else 2


if __name__=="__main__":sys.exit(main())

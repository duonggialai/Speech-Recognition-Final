"""Bounded train/CV-only learning, initialization and equal-budget controls."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from hmmlearn.hmm import GMMHMM
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import yaml

from assignments.bt3.stage03.model import fit_class
from .common import OUT, SOURCE, LABELS, checkpoint, fold_rows, json_write, read, result, scores, sequences, setup, sha, verify_sources, write


def fingerprint() -> str:
    payload={"protocol":sha(Path(__file__).with_name("protocol.yaml")),"script":sha(Path(__file__)),
             "fold":sha(SOURCE/"cv/fold_manifest.csv"),"feature":sha(SOURCE/"cv/stage02_config.yaml"),
             "train_hashes":sha(SOURCE/"cv/train_hashes.json"),"model_source":sha(Path(__file__).parents[1]/"stage03/model.py"),
             "source_baseline":sha(OUT/"SOURCE_SHA256.json")}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def save_or_reuse(path: Path, marker: str, make) -> tuple[dict,bool]:
    if path.exists():
        data=joblib.load(path)
        if data["fingerprint"]!=marker:
            raise ValueError(f"checkpoint fingerprint mismatch: {path}")
        return data,True
    value=make()
    value["fingerprint"]=marker
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    joblib.dump(value,temp)
    temp.replace(path)
    return value,False


def summarize_models(models: dict, train_rows: list[dict], val_rows: list[dict], seq: dict) -> tuple[list[dict],dict]:
    predictions=[]
    for split,group in (("train",train_rows),("validation",val_rows)):
        for row in group:
            sid=row["sample_id"]; x=seq[sid]
            try:
                values=scores(models,x)
                record=result(values,row["label"])
                own=values[row["label"]]/len(x)
                error=""
            except Exception as exc:
                values={};record=result(values,row["label"]);own="";error=f"{type(exc).__name__}: {exc}"
            predictions.append({"split":split,"sample_id":sid,"speaker_id":row["speaker_id"],
                                "true_label":row["label"],"T":len(x),**record,
                                "own_loglik_per_frame":own,"error":error,
                                **{f"score_{k}":values.get(k,"") for k in LABELS}})
    metric={}
    for split,group in (("train",train_rows),("validation",val_rows)):
        rows=[r for r in predictions if r["split"]==split]
        metric[f"{split}_expected"]=len(group)
        metric[f"{split}_success"]=sum(r["status"]=="ok" for r in rows)
        metric[f"{split}_correct"]=sum(r["correct"] for r in rows)
        metric[f"{split}_accuracy"]=metric[f"{split}_correct"]/len(group)
        metric[f"{split}_own_loglik_per_frame"]=float(np.mean([float(r["own_loglik_per_frame"]) for r in rows if r["status"]=="ok"])) if metric[f"{split}_success"] else ""
        metric[f"{split}_mean_true_margin_per_frame"]=float(np.mean([float(r["true_margin"])/int(r["T"]) for r in rows if r["status"]=="ok"])) if metric[f"{split}_success"] else ""
    return predictions,metric


def fit_kmeans_class(data: list[np.ndarray], dim: int, seed: int, em: dict) -> tuple[GMMHMM,dict]:
    states=5; mixes=3
    grouped=[[] for _ in range(states)]
    for seq in data:
        for j,part in enumerate(np.array_split(seq,states)):
            if len(part):grouped[j].append(part)
    means=np.empty((states,mixes,dim));covars=np.empty_like(means);weights=np.empty((states,mixes))
    min_cluster=10**9
    for j,parts in enumerate(grouped):
        x=np.vstack(parts)
        km=KMeans(n_clusters=mixes,init="k-means++",n_init=1,random_state=seed).fit(x)
        count=np.bincount(km.labels_,minlength=mixes)
        if np.any(count==0):raise ValueError(f"empty KMeans cluster in state {j}")
        min_cluster=min(min_cluster,int(count.min()))
        for k in range(mixes):
            chosen=x[km.labels_==k]
            means[j,k]=chosen.mean(axis=0)
            covars[j,k]=np.maximum(chosen.var(axis=0),em["initial_variance_floor"])
        weights[j]=count/count.sum()
    model=GMMHMM(n_components=states,n_mix=mixes,covariance_type="diag",random_state=seed,
                 n_iter=em["n_iter"],tol=em["tol"],implementation="log",init_params="",params="tmcw",
                 covars_prior=em["covariance_prior"],covars_weight=em["covariance_weight"],verbose=False)
    model.n_features=dim
    model.startprob_=np.r_[1.,np.zeros(states-1)]
    model.transmat_=np.zeros((states,states))
    for j in range(states-1):model.transmat_[j,j:j+2]=[em["initial_self_loop"],1-em["initial_self_loop"]]
    model.transmat_[-1,-1]=1.
    model.means_=means;model.covars_=covars;model.weights_=weights
    probe=data[0]
    # Marginal state emission density ignores mixture label permutation.
    init_density=model._compute_log_likelihood(probe)
    init_signature=hashlib.sha256(np.round(init_density,6).tobytes()).hexdigest()
    start=time.perf_counter();model.fit(np.vstack(data),[len(x) for x in data]);elapsed=time.perf_counter()-start
    hist=np.array(list(model.monitor_.history),dtype=float)
    if not len(hist) or not np.isfinite(hist).all() or np.min(model.covars_)<=0:
        raise ValueError("invalid HMM fit")
    occupancy=np.zeros((states,mixes))
    for x in data:
        post=model.predict_proba(x)
        for j in range(states):
            logmix=model._compute_log_weighted_gaussian_densities(x,j)
            z=np.exp(logmix-np.logaddexp.reduce(logmix,axis=1,keepdims=True))
            occupancy[j]+=(post[:,j,None]*z).sum(axis=0)
    return model,{"iterations":len(hist),"stop_reason":"max_iter" if len(hist)>=em["n_iter"] else "tolerance",
                  "fit_seconds":elapsed,"min_covariance":float(np.min(model.covars_)),
                  "min_mixture_occupancy":float(np.min(occupancy)),"min_init_cluster_size":min_cluster,
                  "init_density_sha256":init_signature,"negative_em_steps":int(np.sum(np.diff(hist)<-1e-5))}


def fit_gmm_class(data: list[np.ndarray], seed: int) -> tuple[GaussianMixture,dict]:
    from sklearn.utils import check_random_state
    groups=[[] for _ in range(5)]
    for seq in data:
        for j,part in enumerate(np.array_split(seq,5)):
            if len(part):groups[j].append(part)
    chunks=[np.vstack(parts) for parts in groups]
    means=np.array([x.mean(axis=0) for x in chunks])
    covars=np.array([x.var(axis=0) for x in chunks])
    if np.min(covars)<=0:raise ValueError("nonpositive temporal initial variance")
    weights=np.array([len(x) for x in chunks],dtype=float);weights/=weights.sum()
    precisions=1/covars
    model=GaussianMixture(n_components=5,covariance_type="diag",tol=1e-6,reg_covar=0.,max_iter=300,
                          n_init=1,random_state=seed,weights_init=weights,means_init=means,
                          precisions_init=precisions,init_params="random")
    joined=np.vstack(data)
    model._initialize_parameters(joined,check_random_state(seed))
    if not (np.allclose(model.weights_,weights) and np.allclose(model.means_,means) and np.allclose(model.precisions_,precisions)):
        raise ValueError("sklearn reinitialized supplied temporal GMM parameters")
    start=time.perf_counter();model.fit(joined);elapsed=time.perf_counter()-start
    if not np.isfinite(model.means_).all() or np.min(model.covariances_)<=0:
        raise ValueError("invalid GMM fit")
    return model,{"iterations":int(model.n_iter_),"converged":bool(model.converged_),"fit_seconds":elapsed,
                  "min_covariance":float(np.min(model.covariances_)),"min_weight":float(np.min(model.weights_)),
                  "initialization_api_verified":True}


def gmm_scores(models: dict, x: np.ndarray) -> dict[str,float]:
    return {label:float(np.sum(models[label].score_samples(x))) for label in LABELS}


def main() -> None:
    setup();verify_sources()
    mark=fingerprint(); fpath=OUT/"EXPERIMENT_FINGERPRINT.json"
    if fpath.exists() and json.loads(fpath.read_text(encoding="utf-8"))["fingerprint"]!=mark:
        raise ValueError("Stage08 experiment fingerprint changed")
    json_write(fpath,{"fingerprint":mark,"protocol_sha256":sha(OUT/"protocol.yaml")})
    folds=fold_rows(); seq26=sequences(26,folds);seq39=sequences(39,folds)
    cv_cfg=yaml.safe_load((SOURCE/"cv/protocol.yaml").read_text(encoding="utf-8"))
    em={**cv_cfg["em"],"covariance_prior":cv_cfg["covariance"]["prior"],"covariance_weight":cv_cfg["covariance"]["weight"]}
    all_metrics=[];all_predictions=[];fit_rows=[];subsets=[]
    for fold in range(4):
        fit=[r for r in folds if int(r["validation_fold"])!=fold]
        val=[r for r in folds if int(r["validation_fold"])==fold]
        speakers=sorted({r["speaker_id"] for r in fit})
        ordered=list(np.random.default_rng(42).permutation(speakers))
        if len(speakers)!=21 or len({r["speaker_id"] for r in val})!=7:
            raise ValueError("fold speaker count")
        for n in (7,14,21):
            chosen=set(ordered[:n]);train=[r for r in fit if r["speaker_id"] in chosen]
            assert len(train)==5*n and not chosen & {r["speaker_id"] for r in val}
            subsets.extend({"fold":fold,"n_speakers":n,"speaker_id":speaker,"order":ordered.index(speaker)+1} for speaker in sorted(chosen))
            for m in (1,3):
                spec=(26,5,m);jobname=f"learning_D26_S5_M{m}_F{fold}_N{n}"
                def make_learning():
                    if n==21:
                        base=checkpoint(*spec,fold)
                        return {"models":base["models"],"diagnostics":base["diagnostics"],
                                "fit_status":base["fit_status"],"source":"reused_locked_checkpoint"}
                    models={};diagnostics=[];statuses=[]
                    for label in LABELS:
                        data=[seq26[r["sample_id"]] for r in train if r["label"]==label]
                        try:
                            model,diag=fit_class(data,{"states":5,"mixtures":m},em,42)
                            models[label]=model
                            diagnostics.append({"label":label,"iterations":diag["iterations"],"stop_reason":diag["stop_reason"],
                                                "fit_seconds":diag["fit_seconds"],"min_covariance":diag["min_covariance"],
                                                "min_mixture_occupancy":float(np.min(diag["mixture_occupancy"])),
                                                "negative_em_steps":sum(x is not None and x < -1e-5 for x in diag["deltas"])})
                            statuses.append({"label":label,"status":"ok","error":""})
                        except Exception as exc:statuses.append({"label":label,"status":"failed","error":f"{type(exc).__name__}: {exc}"})
                    return {"models":models,"diagnostics":diagnostics,"fit_status":statuses,"source":"new_fit"}
                job,reused=save_or_reuse(OUT/"jobs"/f"{jobname}.joblib",mark,make_learning)
                models=job["models"]
                for status in job["fit_status"]:
                    diag=next((d for d in job["diagnostics"] if d["label"]==status["label"]),{})
                    fit_rows.append({"experiment":"learning","job":jobname,"fold":fold,"D":26,"S":5,"M":m,"n_speakers":n,"seed":42,
                                     "source":job["source"],"label":status["label"],"status":"ok" if status.get("fit_valid",True) and status.get("status","ok")=="ok" else "failed",
                                     "error":status.get("error",""),"stop_reason":diag.get("stop_reason",""),"iterations":diag.get("iterations",""),
                                     "min_covariance":diag.get("min_covariance",""),"min_mixture_occupancy":diag.get("min_mixture_occupancy",""),
                                     "negative_em_steps":diag.get("negative_em_steps",""),"fit_seconds":diag.get("fit_seconds","")})
                pp,metric=summarize_models(models,train,val,seq26)
                all_metrics.append({"experiment":"learning","job":jobname,"fold":fold,"D":26,"S":5,"M":m,"n_speakers":n,"seed":42,
                                    "source":job["source"],**metric})
                all_predictions.extend({"experiment":"learning","job":jobname,**p} for p in pp)
                print(jobname,"reuse" if reused else job["source"],metric["validation_correct"],flush=True)
    write(OUT/"learning_subsets.csv",subsets)
    write(OUT/"learning_curves.csv",[r for r in all_metrics if r["experiment"]=="learning"])
    write(OUT/"learning_predictions.csv",[r for r in all_predictions if r["experiment"]=="learning"])
    write(OUT/"learning_fit_status.csv",[r for r in fit_rows if r["experiment"]=="learning"])
    # KMeans initialization on the unchanged 21-speaker fit fold.
    init_metrics=[];init_predictions=[];init_fit=[]
    for d in (26,39):
        seq=seq26 if d==26 else seq39
        for seed in (17,42,2026):
            for fold in range(4):
                train=[r for r in folds if int(r["validation_fold"])!=fold]
                val=[r for r in folds if int(r["validation_fold"])==fold]
                jobname=f"init_D{d}_S5_M3_F{fold}_seed{seed}"
                def make_init():
                    models={};diagnostics=[];statuses=[]
                    for label in LABELS:
                        data=[seq[r["sample_id"]] for r in train if r["label"]==label]
                        try:
                            model,diag=fit_kmeans_class(data,d,seed,em)
                            models[label]=model;diagnostics.append({"label":label,**diag})
                            statuses.append({"label":label,"status":"ok","error":""})
                        except Exception as exc:statuses.append({"label":label,"status":"failed","error":f"{type(exc).__name__}: {exc}"})
                    return {"models":models,"diagnostics":diagnostics,"fit_status":statuses,"source":"new_fit"}
                job,reused=save_or_reuse(OUT/"jobs"/f"{jobname}.joblib",mark,make_init)
                for status in job["fit_status"]:
                    diag=next((q for q in job["diagnostics"] if q["label"]==status["label"]),{})
                    init_fit.append({"job":jobname,"fold":fold,"D":d,"S":5,"M":3,"seed":seed,"label":status["label"],
                                     "status":status["status"],"error":status["error"],**{k:diag.get(k,"") for k in ("iterations","stop_reason","min_covariance","min_mixture_occupancy","min_init_cluster_size","init_density_sha256","negative_em_steps","fit_seconds")}})
                pp,metric=summarize_models(job["models"],train,val,seq)
                init_metrics.append({"job":jobname,"fold":fold,"D":d,"S":5,"M":3,"seed":seed,**metric})
                init_predictions.extend({"job":jobname,"D":d,"seed":seed,**p} for p in pp)
                print(jobname,"reuse" if reused else "fit",metric["validation_correct"],flush=True)
    write(OUT/"initialization.csv",init_metrics)
    write(OUT/"initialization_fit_status.csv",init_fit)
    write(OUT/"initialization_predictions.csv",init_predictions)
    # Equal budget, one independent diagonal GMM per class/fold.
    gmm_metrics=[];gmm_pred=[];gmm_fit=[]
    for fold in range(4):
        train=[r for r in folds if int(r["validation_fold"])!=fold]
        val=[r for r in folds if int(r["validation_fold"])==fold]
        jobname=f"gmm_D26_K5_F{fold}"
        def make_gmm():
            models={};diagnostics=[];statuses=[]
            for label in LABELS:
                data=[seq26[r["sample_id"]] for r in train if r["label"]==label]
                try:
                    model,diag=fit_gmm_class(data,42)
                    models[label]=model;diagnostics.append({"label":label,**diag})
                    statuses.append({"label":label,"status":"ok","error":""})
                except Exception as exc:statuses.append({"label":label,"status":"failed","error":f"{type(exc).__name__}: {exc}"})
            return {"models":models,"diagnostics":diagnostics,"fit_status":statuses,"source":"new_fit"}
        job,reused=save_or_reuse(OUT/"jobs"/f"{jobname}.joblib",mark,make_gmm)
        models=job["models"]
        for status in job["fit_status"]:
            diag=next((q for q in job["diagnostics"] if q["label"]==status["label"]),{})
            gmm_fit.append({"job":jobname,"fold":fold,"label":status["label"],"status":status["status"],"error":status["error"],
                            **{k:diag.get(k,"") for k in ("iterations","converged","fit_seconds","min_covariance","min_weight","initialization_api_verified")}})
        for row in val:
            x=seq26[row["sample_id"]]
            try:
                values=gmm_scores(models,x);rr=result(values,row["label"]);error=""
                # Permutation must leave frame-independent summed score invariant.
                rng=np.random.default_rng(42);perm=rng.permutation(len(x))
                max_delta=max(abs(values[k]-float(np.sum(models[k].score_samples(x[perm])))) for k in LABELS)
                if max_delta>1e-8:raise ValueError("GMM order invariance failed")
            except Exception as exc:
                values={};rr=result(values,row["label"]);error=f"{type(exc).__name__}: {exc}";max_delta=""
            gmm_pred.append({"job":jobname,"fold":fold,"sample_id":row["sample_id"],"speaker_id":row["speaker_id"],
                             "true_label":row["label"],"T":len(x),**rr,"error":error,"max_order_score_delta":max_delta,
                             **{f"score_{k}":values.get(k,"") for k in LABELS}})
        group=[r for r in gmm_pred if r["fold"]==fold]
        gmm_metrics.append({"fold":fold,"n_expected":35,"n_success":sum(r["status"]=="ok" for r in group),
                            "n_correct":sum(r["correct"] for r in group),"accuracy":sum(r["correct"] for r in group)/35,
                            "max_order_score_delta":max((float(r["max_order_score_delta"]) for r in group if r["status"]=="ok"),default="")})
        print(jobname,"reuse" if reused else "fit",gmm_metrics[-1]["n_correct"],flush=True)
    write(OUT/"equal_budget.csv",gmm_metrics)
    write(OUT/"equal_budget_predictions.csv",gmm_pred)
    write(OUT/"equal_budget_fit_status.csv",gmm_fit)
    verify_sources()
    json_write(OUT/"experiments_status.json",{"result":"complete","learning_jobs":24,"learning_new_fit_target":80,
              "initialization_jobs":24,"initialization_fit_target":120,"gmm_jobs":4,"gmm_fit_target":20,
              "learning_fit_rows":len([r for r in fit_rows if r["experiment"]=="learning"]),
              "initialization_fit_rows":len(init_fit),"gmm_fit_rows":len(gmm_fit)})
    print("experiments complete",flush=True)


if __name__=="__main__":main()

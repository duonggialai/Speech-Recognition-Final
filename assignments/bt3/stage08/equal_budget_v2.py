"""Correct sklearn 1.5.2 precision-attribute check; retain failed first attempt."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.utils import check_random_state

from .common import OUT, SOURCE, LABELS, fold_rows, json_write, read, result, sequences, setup, sha, verify_sources, write


class CheckedGaussianMixture(GaussianMixture):
    """Observe that supplied initial values survive sklearn's init path."""

    def _initialize(self, X, resp):
        super()._initialize(X, resp)
        if not (np.array_equal(self.weights_, self.weights_init)
                and np.array_equal(self.means_, self.means_init)
                and np.allclose(self.precisions_cholesky_**2, self.precisions_init, atol=1e-12)):
            raise ValueError("sklearn changed supplied GMM initialization")
        self.checked_initialization_count = getattr(self,"checked_initialization_count",0)+1


def fit_one(data: list[np.ndarray]) -> tuple[CheckedGaussianMixture,dict]:
    groups=[[] for _ in range(5)]
    for seq in data:
        for j,part in enumerate(np.array_split(seq,5)):
            if len(part):groups[j].append(part)
    chunks=[np.vstack(parts) for parts in groups]
    means=np.array([x.mean(axis=0) for x in chunks])
    covars=np.array([x.var(axis=0) for x in chunks])
    if np.min(covars)<=0:raise ValueError("nonpositive temporal initial variance")
    weights=np.array([len(x) for x in chunks],dtype=float);weights/=weights.sum()
    model=CheckedGaussianMixture(n_components=5,covariance_type="diag",tol=1e-6,reg_covar=0.,max_iter=300,
                                 n_init=1,random_state=42,weights_init=weights,means_init=means,
                                 precisions_init=1/covars,init_params="random")
    start=time.perf_counter();model.fit(np.vstack(data));elapsed=time.perf_counter()-start
    if model.checked_initialization_count!=1 or not np.isfinite(model.means_).all() or np.min(model.covariances_)<=0:
        raise ValueError("invalid GMM fit or init count")
    return model,{"iterations":int(model.n_iter_),"converged":bool(model.converged_),"fit_seconds":elapsed,
                  "min_covariance":float(np.min(model.covariances_)),"min_weight":float(np.min(model.weights_)),
                  "initialization_api_verified":True,"initialization_calls":model.checked_initialization_count}


def main() -> None:
    setup();verify_sources()
    # Preserve the failed API-check attempt and all its zero-fit checkpoints.
    for name in ("equal_budget.csv","equal_budget_predictions.csv","equal_budget_fit_status.csv"):
        earlier=OUT/name
        archive=OUT/("equal_budget_api_check_failed_"+name)
        if not archive.exists():shutil.copyfile(earlier,archive)
    marker=hashlib.sha256(json.dumps({"script":sha(Path(__file__)),"protocol":sha(OUT/"protocol.yaml"),
                                      "train_hashes":sha(SOURCE/"cv/train_hashes.json"),"fold":sha(SOURCE/"cv/fold_manifest.csv")},sort_keys=True).encode()).hexdigest()
    folds=fold_rows();seq=sequences(26,folds)
    metrics=[];predictions=[];fit_status=[]
    for fold in range(4):
        train=[r for r in folds if int(r["validation_fold"])!=fold]
        val=[r for r in folds if int(r["validation_fold"])==fold]
        jobname=f"gmm_v2_D26_K5_F{fold}"
        path=OUT/"jobs"/f"{jobname}.joblib"
        if path.exists():
            job=joblib.load(path)
            if job["fingerprint"]!=marker:raise ValueError("GMM v2 checkpoint fingerprint")
            reused=True
        else:
            models={};diagnostics=[];statuses=[]
            for label in LABELS:
                data=[seq[r["sample_id"]] for r in train if r["label"]==label]
                try:
                    model,diag=fit_one(data)
                    models[label]=model;diagnostics.append({"label":label,**diag})
                    statuses.append({"label":label,"status":"ok","error":""})
                except Exception as exc:statuses.append({"label":label,"status":"failed","error":f"{type(exc).__name__}: {exc}"})
            job={"models":models,"diagnostics":diagnostics,"fit_status":statuses,"fingerprint":marker}
            temp=path.with_suffix(".tmp");joblib.dump(job,temp);temp.replace(path);reused=False
        for status in job["fit_status"]:
            diag=next((x for x in job["diagnostics"] if x["label"]==status["label"]),{})
            fit_status.append({"job":jobname,"fold":fold,"label":status["label"],"status":status["status"],"error":status["error"],
                               **{k:diag.get(k,"") for k in ("iterations","converged","fit_seconds","min_covariance","min_weight","initialization_api_verified","initialization_calls")}})
        for row in val:
            sid=row["sample_id"];x=seq[sid]
            try:
                values={label:float(np.sum(job["models"][label].score_samples(x))) for label in LABELS}
                rr=result(values,row["label"])
                rng=np.random.default_rng(42);index=rng.permutation(len(x))
                max_delta=max(abs(values[k]-float(np.sum(job["models"][k].score_samples(x[index])))) for k in LABELS)
                if max_delta>1e-8:raise ValueError("GMM order invariance")
                error=""
            except Exception as exc:
                values={};rr=result(values,row["label"]);max_delta="";error=f"{type(exc).__name__}: {exc}"
            predictions.append({"job":jobname,"fold":fold,"sample_id":sid,"speaker_id":row["speaker_id"],
                                "true_label":row["label"],"T":len(x),**rr,"error":error,"max_order_score_delta":max_delta,
                                **{f"score_{k}":values.get(k,"") for k in LABELS}})
        group=[r for r in predictions if r["fold"]==fold]
        metrics.append({"fold":fold,"n_expected":35,"n_success":sum(r["status"]=="ok" for r in group),
                        "n_correct":sum(r["correct"] for r in group),"accuracy":sum(r["correct"] for r in group)/35,
                        "max_order_score_delta":max((float(r["max_order_score_delta"]) for r in group if r["status"]=="ok"),default="")})
        print(jobname,"reuse" if reused else "fit",metrics[-1]["n_correct"],flush=True)
    write(OUT/"equal_budget.csv",metrics)
    write(OUT/"equal_budget_predictions.csv",predictions)
    write(OUT/"equal_budget_fit_status.csv",fit_status)
    verify_sources()
    json_write(OUT/"equal_budget_v2_status.json",{"result":"complete","pre_fit_api_check_failures":20,
               "gmm_fit_rows":len(fit_status),"success":sum(r["status"]=="ok" for r in fit_status),
               "source_failure_tables_preserved":True,"reg_covar":0.0,"tol_average":1e-6})


if __name__=="__main__":main()

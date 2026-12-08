"""Change only the order of saved CV validation feature rows, without refitting."""
from __future__ import annotations

import time
import numpy as np

from .common import OUT, SOURCE, LABELS, checkpoint, fold_rows, json_write, read, result, scores, sequences, setup, verify_sources, write


def main() -> None:
    start=time.perf_counter();setup();verify_sources()
    folds=fold_rows()
    stored={(int(r["dimensions"]),int(r["states"]),int(r["mixtures"]),r["sample_id"]):r
            for r in read(SOURCE/"cv/grid_predictions.csv")}
    values=[]
    for d in (13,26):
        seq=sequences(d,folds)
        for fold in range(4):
            model=checkpoint(d,5,1,fold)["models"]
            val=[r for r in folds if int(r["validation_fold"])==fold]
            for row in val:
                sid=row["sample_id"];x=seq[sid];n=len(x)
                cases={"original":np.arange(n),"reverse":np.arange(n-1,-1,-1)}
                for seed in (17,42,2026):cases[f"shuffle_{seed}"]=np.random.default_rng(seed).permutation(n)
                reference=stored[d,5,1,sid]
                for name,index in cases.items():
                    if len(index)!=n or not np.array_equal(np.sort(index),np.arange(n)):
                        raise ValueError("frame permutation changed row inventory")
                    z=x[index]
                    if not np.array_equal(np.sort(z,axis=0),np.sort(x,axis=0)):
                        raise ValueError("frame values changed")
                    try:
                        likelihood=scores(model,z)
                        rr=result(likelihood,row["label"]);error=""
                        if name=="original":
                            for label in LABELS:
                                if not np.isclose(likelihood[label],float(reference[f"score_{label}"]),atol=1e-7,rtol=1e-10):
                                    raise ValueError("original sequence score mismatch")
                    except Exception as exc:
                        likelihood={};rr=result(likelihood,row["label"]);error=f"{type(exc).__name__}: {exc}"
                    values.append({"D":d,"S":5,"M":1,"fold":fold,"sample_id":sid,"speaker_id":row["speaker_id"],
                                   "true_label":row["label"],"T":n,"transformation":name,**rr,
                                   "own_loglik_per_frame":likelihood.get(row["label"],float("nan"))/n if likelihood else "",
                                   "true_margin_per_frame":rr["true_margin"]/n if likelihood else "",
                                   "error":error,**{f"score_{k}":likelihood.get(k,"") for k in LABELS}})
        print("order D",d,flush=True)
    write(OUT/"order_by_sample.csv",values)
    summaries=[]
    for d in (13,26):
        original={r["sample_id"]:r for r in values if r["D"]==d and r["transformation"]=="original"}
        for name in ("original","reverse","shuffle_17","shuffle_42","shuffle_2026"):
            group=[r for r in values if r["D"]==d and r["transformation"]==name]
            successes=[r for r in group if r["status"]=="ok"]
            summaries.append({"D":d,"transformation":name,"n_expected":140,"n_success":len(successes),
                              "n_failed":140-len(successes),"n_correct":sum(r["correct"] for r in group),
                              "accuracy":sum(r["correct"] for r in group)/140,
                              "changed_label_vs_original":sum(r["predicted_label"]!=original[r["sample_id"]]["predicted_label"] for r in successes),
                              "mean_own_loglik_per_frame":float(np.mean([r["own_loglik_per_frame"] for r in successes])) if successes else "",
                              "mean_true_margin_per_frame":float(np.mean([r["true_margin_per_frame"] for r in successes])) if successes else ""})
    write(OUT/"order_sensitivity.csv",summaries)
    verify_sources()
    json_write(OUT/"order_status.json",{"result":"complete","rows":len(values),"seconds":time.perf_counter()-start})
    print("order complete",len(values),flush=True)


if __name__=="__main__":main()

"""Small fit-fold-only audit of hmmlearn diagonal covariance updates."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import yaml
from assignments.bt3.stage03.model import fit_class, temporal_initialization
from assignments.bt3.stage01.analysis import write_csv,write_json


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id",default="prior_audit_20261208")
    args=parser.parse_args()
    root=args.project_root.resolve()
    cfg=yaml.safe_load(Path(__file__).with_name("protocol.yaml").read_text(encoding="utf-8"))
    out=root/"results/bt3/stage04"/args.run_id
    out.mkdir(parents=True,exist_ok=False)
    shutil_source=Path(__file__).with_name("protocol.yaml")
    (out/"protocol.yaml").write_bytes(shutil_source.read_bytes())
    fold=list(csv.DictReader((root/cfg["fold_manifest"]).open(encoding="utf-8")))
    cache=root/"results/bt3/stage02"/cfg["stage02_run"]
    index={(r["sample_id"],r["region"]):r["key"] for r in csv.DictReader((cache/"cache_index.csv").open(encoding="utf-8"))}
    rows=[]; history=[]; fingerprints=[]
    for spec_name,spec in (("small",{"dimensions":13,"states":3,"mixtures":1}),("large",{"dimensions":39,"states":5,"mixtures":3})):
        for label in "aeiou":
            ids=[r["sample_id"] for r in fold if r["validation_fold"]!="0" and r["label"]==label]
            sequences=[]
            for sid in ids:
                with np.load(cache/"cache"/f'{index[sid,"full_speech"]}.npz') as z: sequences.append(z[f'D{spec["dimensions"]}'].astype(float))
            init=temporal_initialization(sequences,spec["states"],spec["mixtures"],.05)
            fingerprints.append({"spec":spec_name,"label":label,"seed_independent_by_source":True,"initialization_type":"deterministic temporal/C0 quantile; no RNG call","means_norm":float(np.linalg.norm(init[0]))})
            for policy,alpha,beta in (("stage03_prior",0.,.01),("neutral_ml",-1.5,0.)):
                em={**cfg["em"],"covariance_prior":alpha,"covariance_weight":beta}
                try:
                    model,diag=fit_class(sequences,spec,em,42)
                    rows.append({"spec":spec_name,"label":label,"policy":policy,"status":"ok","error":"","iterations":diag["iterations"],"stop_reason":diag["stop_reason"],"last_delta":diag["deltas"][-1],"final_score":diag["train_score_after_update"],"min_variance":diag["min_covariance"],"min_mixture_occupancy":min(min(x) for x in diag["mixture_occupancy"]),"seconds":diag["fit_seconds"]})
                    for i,(score,delta) in enumerate(zip(diag["history"],diag["deltas"]),1):history.append({"spec":spec_name,"label":label,"policy":policy,"iteration":i,"log_likelihood":score,"delta":delta})
                except Exception as exc:rows.append({"spec":spec_name,"label":label,"policy":policy,"status":"failed","error":f"{type(exc).__name__}: {exc}"})
    write_csv(out/"prior_audit.csv",rows,["spec","label","policy","status","error","iterations","stop_reason","last_delta","final_score","min_variance","min_mixture_occupancy","seconds"])
    write_csv(out/"prior_history.csv",history,["spec","label","policy","iteration","log_likelihood","delta"])
    write_csv(out/"init_audit.csv",fingerprints,["spec","label","seed_independent_by_source","initialization_type","means_norm"])
    print(out)


if __name__=="__main__":main()

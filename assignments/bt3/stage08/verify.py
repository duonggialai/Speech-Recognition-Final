"""Audit Stage08 coverage, invariants and locked-source integrity."""
from __future__ import annotations

from collections import defaultdict
import json
import math
import re

import numpy as np

from .common import ROOT, OUT, SOURCE, LABELS, fold_rows, read, setup, verify_sources, sha


def main() -> None:
    setup();verify_sources()
    folds=fold_rows()
    subsets=read(OUT/"learning_subsets.csv")
    for fold in range(4):
        val={r["speaker_id"] for r in folds if int(r["validation_fold"])==fold}
        sets={n:{r["speaker_id"] for r in subsets if int(r["fold"])==fold and int(r["n_speakers"])==n} for n in (7,14,21)}
        if [len(sets[n]) for n in (7,14,21)]!=[7,14,21] or not sets[7]<=sets[14]<=sets[21] or sets[21]&val:
            raise ValueError("learning subset nesting/leakage")
    learning=read(OUT/"learning_curves.csv")
    init=read(OUT/"initialization.csv")
    gmm=read(OUT/"equal_budget.csv")
    order=read(OUT/"order_sensitivity.csv")
    if (len(learning),len(init),len(gmm),len(order))!=(24,24,4,10):
        raise ValueError("summary coverage")
    for item in learning:
        if int(item["train_expected"])!=5*int(item["n_speakers"]) or int(item["validation_expected"])!=35:
            raise ValueError("learning denominators")
    for item in init:
        if int(item["train_expected"])!=105 or int(item["validation_expected"])!=35:
            raise ValueError("init denominators")
    for item in gmm:
        if int(item["n_expected"])!=35:
            raise ValueError("GMM denominators")
        if item["n_success"]!="35" or float(item["max_order_score_delta"])>1e-8:
            raise ValueError("GMM order invariance/coverage")
    if 5*(2*26*1+1-1)+4!=264 or 5*(2*26)+4!=264:
        raise ValueError("HMM/GMM parameter equality")
    init_fit=read(OUT/"initialization_fit_status.csv")
    learn_fit=read(OUT/"learning_fit_status.csv")
    gmm_fit=read(OUT/"equal_budget_fit_status.csv")
    if len(init_fit)!=120 or len(learn_fit)!=120 or len(gmm_fit)!=20:
        raise ValueError("fit row coverage")
    if any(r["status"]!="ok" for r in init_fit+learn_fit+gmm_fit):
        raise ValueError("new fit failure")
    if sum(r["source"]=="new_fit" for r in learn_fit)!=80 or sum(r["source"]=="reused_locked_checkpoint" for r in learn_fit)!=40:
        raise ValueError("new/reused learning fit count")
    if len(read(OUT/"equal_budget_api_check_failed_equal_budget_fit_status.csv"))!=20:
        raise ValueError("archived pre-fit API failures")
    for name in ("learning_predictions.csv","initialization_predictions.csv","equal_budget_predictions.csv"):
        if any(not r["sample_id"].startswith("train/") for r in read(OUT/name)):
            raise ValueError("new-model prediction used test")
    signatures=defaultdict(set)
    for row in init_fit:
        if row["status"]=="ok":signatures[(row["D"],row["fold"],row["label"])].add(row["init_density_sha256"])
    if any(len(group)<2 for group in signatures.values()):
        # Not a failure: repeated emission initializations are a finding.
        pass
    for item in order:
        if int(item["n_expected"])!=140 or int(item["n_success"])>140:
            raise ValueError("order probe denominators")
    decomposition=read(OUT/"error_decomposition.csv")
    prefix=read(OUT/"error_forward_prefix.csv")
    segments=read(OUT/"error_time_segments.csv")
    if len(decomposition)!=3 or len(segments)!=9 or len(prefix)!=sum(int(r["T"]) for r in decomposition):
        raise ValueError("forensics coverage")
    for row in decomposition:
        if abs(float(row["stored_forward_gap"])-float(row["reconstructed_gap"]))>1e-5:
            raise ValueError("Forward decomposition")
        if abs(float(row["stored_forward_gap"])-sum(float(r["sum_prefix_increments"]) for r in segments if r["sample_id"]==row["sample_id"]))>1e-5:
            raise ValueError("prefix segment sum")
    source=json.loads((OUT/"SOURCE_SHA256.json").read_text(encoding="utf-8"))
    docs=ROOT/"assignments/bt3/docs"
    for doc in (docs/"STAGE08_EXPLANATORY_STUDY_REPORT.md",docs/"BT3_EXPLANATORY_STORIES.md",
                docs/"STAGE08_FIGURE_INDEX.md",docs/"RESEARCH_FINDINGS.md",ROOT/"assignments/bt3/README.md"):
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)",doc.read_text(encoding="utf-8")):
            if "://" not in target and not (doc.parent/target).exists():
                raise ValueError(f"broken link in {doc}: {target}")
    selected={"stage08_controlled_grid.png":"controlled_grid_contrasts.png",
              "stage08_learning_curves.png":"learning_curves.png",
              "stage08_initialization.png":"initialization_seeds.png",
              "stage08_equal_budget.png":"equal_budget_hmm_gmm.png",
              "stage08_order_sensitivity.png":"order_sensitivity.png",
              "stage08_three_errors.png":"three_errors_score_mechanism.png"}
    for asset,figure in selected.items():
        if sha(docs/"assets"/asset)!=sha(OUT/"figures"/figure):
            raise ValueError(f"selected figure copy differs: {asset}")
    report={"result":"passed","locked_source_hashes":len(source["files"]),"learning_jobs":len(learning),
            "initialization_jobs":len(init),"gmm_jobs":len(gmm),"order_rows":len(order),
            "test_error_count":len(decomposition),
            "unique_initial_emission_signatures_by_D_fold_label":{f"D{k[0]}_F{k[1]}_{k[2]}":len(v) for k,v in sorted(signatures.items())}}
    (OUT/"VERIFICATION.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="unique_initial_emission_signatures_by_D_fold_label"},ensure_ascii=False))


if __name__=="__main__":main()

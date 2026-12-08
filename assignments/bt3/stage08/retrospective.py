"""Analyze the locked grid and its CV checkpoints without fitting."""
from __future__ import annotations

from collections import defaultdict
import time

import numpy as np

from .common import OUT, SOURCE, LABELS, checkpoint, fold_rows, json_write, read, result, sequences, setup, verify_sources, write

CONTRASTS = [("feature13", (13,5,1)), ("selected", (26,5,1)), ("feature39", (39,5,1)),
             ("state3", (26,3,1)), ("state4", (26,4,1)), ("mixture2", (26,5,2)),
             ("mixture3", (26,5,3)), ("runner26", (26,4,3)), ("runner39", (39,4,2)),
             ("large39", (39,5,3))]


def key(row: dict) -> tuple[int,int,int]:
    return tuple(int(row[name]) for name in ("dimensions", "states", "mixtures"))


def main() -> None:
    start = time.perf_counter()
    setup()
    folds = fold_rows()
    summary = read(SOURCE / "cv/grid_summary.csv")
    pred = read(SOURCE / "cv/grid_predictions.csv")
    diag = read(SOURCE / "cv/grid_diagnostics.csv")
    if len(summary) != 27 or len(pred) != 3780 or len(diag) != 540:
        raise ValueError("grid coverage")
    by_key = {(key(r), r["sample_id"]): r for r in pred}
    ids = sorted({r["sample_id"] for r in folds})
    if len(ids) != 140 or len(by_key) != 27*140 or any(r["status"] != "ok" for r in pred):
        raise ValueError("OOF coverage")
    selected = (26,5,1)
    pairs, details = [], []
    for name, spec in CONTRASTS:
        candidate = [by_key[spec,sid] for sid in ids]
        changed = [sid for sid in ids if by_key[spec,sid]["predicted_label"] != by_key[selected,sid]["predicted_label"]]
        a_only = [sid for sid in ids if by_key[selected,sid]["correct"] == "1" and by_key[spec,sid]["correct"] == "0"]
        b_only = [sid for sid in ids if by_key[selected,sid]["correct"] == "0" and by_key[spec,sid]["correct"] == "1"]
        item = next(r for r in summary if key(r) == spec)
        dd = [r for r in diag if key(r) == spec]
        pairs.append({"comparison": name, "D":spec[0], "S":spec[1], "M":spec[2],
                      "correct_140": sum(r["correct"] == "1" for r in candidate),
                      "changed_vs_selected": len(changed), "selected_only_correct":len(a_only),
                      "contrast_only_correct":len(b_only), "both_wrong":sum(by_key[selected,sid]["correct"] == "0" and by_key[spec,sid]["correct"] == "0" for sid in ids),
                      "true_rank_1":sum(result({k:float(r[f"score_{k}"]) for k in LABELS}, r["true_label"])["true_rank"] == 1 for r in candidate),
                      "free_parameters_per_hmm":int(item["free_parameters"]),
                      "min_covariance":min(float(r["min_covariance"]) for r in dd),
                      "min_mixture_occupancy":min(float(r["min_mixture_occupancy"]) for r in dd),
                      "fit_seconds":float(item["fit_seconds"])})
        for sid in ids:
            r = by_key[spec,sid]
            scores_ = {k:float(r[f"score_{k}"]) for k in LABELS}
            detail = result(scores_,r["true_label"])
            details.append({"comparison":name,"D":spec[0],"S":spec[1],"M":spec[2],
                            "sample_id":sid,"speaker_id":r["speaker_id"],"fold":r["fold"],
                            "true_label":r["true_label"],"T":r["T"],**detail,
                            "changed_vs_selected":int(r["predicted_label"]!=by_key[selected,sid]["predicted_label"]),
                            "selected_correct":by_key[selected,sid]["correct"]})
    write(OUT / "contrasts.csv",pairs)
    write(OUT / "contrasts_by_sample.csv",details)
    aggregate=[]
    for name,_ in CONTRASTS:
        group=[r for r in details if r["comparison"]==name]
        for dimension in ("fold","speaker_id","true_label"):
            for value in sorted({r[dimension] for r in group}):
                rows=[r for r in group if r[dimension]==value]
                aggregate.append({"comparison":name,"grouping":dimension,"group":value,"n":len(rows),
                                  "correct":sum(r["correct"] for r in rows),
                                  "changed_vs_selected":sum(r["changed_vs_selected"] for r in rows),
                                  "mean_true_margin_per_frame":float(np.mean([float(r["true_margin"])/int(r["T"]) for r in rows]))})
    write(OUT / "contrasts_by_group.csv",aggregate)
    speaker_table=[]
    for speaker in sorted({r["speaker_id"] for r in folds}):
        remaining=[sid for sid in ids if by_key[selected,sid]["speaker_id"]!=speaker]
        assert len(remaining)==135
        counts={key(r):sum(by_key[key(r),sid]["correct"]=="1" for sid in remaining) for r in summary}
        best=max(counts.values())
        for spec,count in sorted(counts.items()):
            speaker_table.append({"removed_speaker":speaker,"D":spec[0],"S":spec[1],"M":spec[2],
                                  "correct_135":count,"best_correct_135":best,"tied_for_best":int(count==best),
                                  "gap_to_selected":count-counts[selected]})
    write(OUT / "speaker_sensitivity.csv",speaker_table)
    # Same-D likelihood diagnostics: evaluate each class only on its own label.
    likelihood=[]
    for spec in [(26,3,1),(26,4,1),(26,5,1),(26,5,2),(26,5,3),(26,4,3)]:
        seq=sequences(26,folds)
        for fold in range(4):
            job=checkpoint(*spec,fold)
            for label in LABELS:
                model=job["models"][label]
                for split in ("fit","validation"):
                    rows=[r for r in folds if r["label"]==label and (int(r["validation_fold"])==fold)==(split=="validation")]
                    values=[model.score(seq[r["sample_id"]])/len(seq[r["sample_id"]]) for r in rows]
                    likelihood.append({"D":spec[0],"S":spec[1],"M":spec[2],"fold":fold,"label":label,
                                       "split":split,"n_sequences":len(rows),"n_frames":sum(len(seq[r["sample_id"]]) for r in rows),
                                       "mean_own_loglik_per_frame":float(np.mean(values)),
                                       "pooled_own_loglik_per_frame":float(np.sum([v*len(seq[r["sample_id"]]) for v,r in zip(values,rows)])/sum(len(seq[r["sample_id"]]) for r in rows))})
    write(OUT / "same_D_train_validation_likelihood.csv",likelihood)
    verify_sources()
    json_write(OUT / "retrospective_status.json",{"result":"complete","contrast_rows":len(pairs),
              "sample_rows":len(details),"speaker_sensitivity_rows":len(speaker_table),
              "likelihood_rows":len(likelihood),"seconds":time.perf_counter()-start})
    print("retrospective complete",len(pairs),len(details),len(speaker_table),len(likelihood))


if __name__ == "__main__":
    main()

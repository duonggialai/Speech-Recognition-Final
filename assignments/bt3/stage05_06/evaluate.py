"""Evaluate one locked, reloaded BT3 bundle on the official 70-WAV test split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from assignments.bt3.stage01.analysis import read_pcm, write_csv, write_json
from assignments.bt3.stage05_06.inference import predict_file

LABELS = "aeiou"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path, encoding="utf-8") -> list[dict]:
    with path.open(encoding=encoding, newline="") as file:
        return list(csv.DictReader(file))


def viterbi_figure(path: Path, feature: dict, states: np.ndarray, predicted: str,
                   true: str, spec: dict, dest: Path, sid: str) -> None:
    samples, sr, _, _ = read_pcm(path)
    times = feature["times"]
    x = feature[f'D{spec["dimensions"]}']
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(np.arange(len(samples))/sr, samples[:,0], lw=.55)
    axes[0].set_ylabel("Waveform")
    extent = [times[0]-0.005, times[-1]+0.005, -.5, spec["dimensions"]-.5]
    im = axes[1].imshow(x.T, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    fig.colorbar(im, ax=axes[1], label="MFCC coefficient value")
    axes[1].set_ylabel("MFCC index (0-based)")
    axes[2].step(times, states, where="mid", color="#c15b2a")
    axes[2].set(xlabel="Time in original WAV (s), frame centers", ylabel="HMM state (0-based)",
                yticks=range(spec["states"]), xlim=(0, len(samples)/sr))
    fig.suptitle(f"{sid} | true=/{true}/ predicted=/{predicted}/ | {'correct' if true==predicted else 'wrong'} | D{spec['dimensions']}/S{spec['states']}/M{spec['mixtures']}")
    fig.tight_layout(); fig.savefig(dest, dpi=180); plt.close(fig)


def run(root: Path, out: Path) -> dict:
    cv = out / "cv"
    retrain = out / "retrain"
    test_out = out / "test"
    test_out.mkdir(parents=True, exist_ok=True)
    (test_out / "figures").mkdir(exist_ok=True)
    lock_path = cv / "MODEL_SELECTION_LOCK.json"
    bundle_path = retrain / "final_bundle.joblib"
    lock_hash = sha(lock_path)
    bundle_hash = sha(bundle_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    bundle = joblib.load(bundle_path)
    if bundle["lock_sha256"] != lock_hash or bundle["selected"] != lock["selected"] or set(bundle["models"]) != set(LABELS):
        raise ValueError("lock and saved bundle disagree")
    if bundle["protocol_sha256"]!=lock["protocol_sha256"] or sha(cv/"stage02_config.yaml")!=lock["stage02_config_sha256"] or bundle["feature_config"]!=yaml.safe_load((cv/"stage02_config.yaml").read_text(encoding="utf-8")):
        raise ValueError("bundle preprocessing/protocol differs from CV lock")
    prior = test_out / "test_metrics.json"
    if prior.exists():
        old = json.loads(prior.read_text(encoding="utf-8"))
        if old["bundle_sha256"] != bundle_hash or old["lock_sha256"] != lock_hash:
            raise ValueError("existing test output belongs to different bundle/lock")
    manifest = read_csv(root / "configs/vowel_split.csv", "utf-8-sig")
    train_speakers = {r["speaker_id"] for r in manifest if r["official_split"] == "train"}
    test_rows = sorted((r for r in manifest if r["official_split"] == "test"), key=lambda r:r["sample_id"])
    if len(test_rows) != 70 or len({r["sample_id"] for r in test_rows}) != 70 or len({r["speaker_id"] for r in test_rows}) != 14 or train_speakers & {r["speaker_id"] for r in test_rows}:
        raise ValueError("official test split invalid")
    # Persist selection before any test prediction/score is computed.
    chosen = np.random.default_rng(42).choice([r["sample_id"] for r in test_rows], size=5, replace=False).tolist()
    selection_path = test_out / "viterbi_selection.csv"
    if selection_path.exists() and [r["sample_id"] for r in read_csv(selection_path)] != chosen:
        raise ValueError("pre-existing Viterbi selection differs")
    write_csv(selection_path, [{"order": i+1, "sample_id": sid, "seed": 42} for i,sid in enumerate(chosen)], ["order", "sample_id", "seed"])
    log=logging.getLogger("bt3.stage05_06.test")
    log.setLevel(logging.INFO)
    log.propagate=False
    if not log.handlers:
        formatter=logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (logging.FileHandler(test_out/"run.log",encoding="utf-8"),logging.StreamHandler()):
            handler.setFormatter(formatter)
            log.addHandler(handler)
    start=time.perf_counter()
    predictions=[];paths=[];provenance=[];viterbi_status=[]
    for row in test_rows:
        sid=row["sample_id"]
        path=root/row["path"]
        item={"sample_id":sid,"speaker_id":row["speaker_id"],"official_split":"test","path":row["path"],
              "true_label":row["label"],"status":"failed","error":"","T":"","predicted_label":"","correct":0}
        try:
            source_sha=sha(path)
            provenance.append({"sample_id":sid,"source_sha256":source_sha,"path":row["path"]})
            result,aux=predict_file(bundle,path,source_sha)
            item.update(result)
            item.update(status="ok",correct=int(result["predicted_label"]==row["label"]))
            if sid in chosen:
                try:
                    model=bundle["models"][result["predicted_label"]]
                    path_score,states=model.decode(aux["x"],algorithm="viterbi")
                    times=aux["feature"]["times"]
                    if len(states)!=len(aux["x"]) or len(times)!=len(states) or not np.isfinite(path_score):
                        raise ValueError("Viterbi length/score invalid")
                    if np.any(np.diff(states)<0) or np.any(np.diff(states)>1) or np.min(states)<0 or np.max(states)>=lock["selected"]["states"]:
                        raise ValueError("Viterbi transition invalid")
                    for frame_index,(t,state) in enumerate(zip(times,states)):
                        paths.append({"sample_id":sid,"predicted_label":result["predicted_label"],"frame_index":frame_index,
                                      "time_seconds":float(t),"state_0_based":int(state),"viterbi_log_score":float(path_score)})
                    viterbi_figure(path,aux["feature"],states,result["predicted_label"],row["label"],lock["selected"],
                                   test_out/"figures"/f"viterbi_{sid.replace('/','_')}.png",sid)
                    viterbi_status.append({"sample_id":sid,"status":"ok","T":len(states),"predicted_label":result["predicted_label"],"path_score":float(path_score),"error":""})
                except Exception as exc:
                    viterbi_status.append({"sample_id":sid,"status":"failed","T":"","predicted_label":result["predicted_label"],"path_score":"","error":f"{type(exc).__name__}: {exc}"})
                    log.exception("Viterbi %s failed",sid)
        except Exception as exc:
            item["error"]=f"{type(exc).__name__}: {exc}"
            if sid in chosen:
                viterbi_status.append({"sample_id":sid,"status":"failed","T":"","predicted_label":"","path_score":"","error":item["error"]})
            log.exception("test %s failed",sid)
        predictions.append(item)
    cols=["sample_id","speaker_id","official_split","path","true_label","status","error","T","predicted_label","correct","full_start","full_end",*[f"score_{x}" for x in LABELS]]
    write_csv(test_out/"test_predictions.csv",predictions,cols)
    write_csv(test_out/"test_scores.csv",[{k:r.get(k,"") for k in ("sample_id","predicted_label",*[f"score_{x}" for x in LABELS])} for r in predictions],["sample_id","predicted_label",*[f"score_{x}" for x in LABELS]])
    write_csv(test_out/"test_processing_status.csv",[{k:r.get(k,"") for k in ("sample_id","status","error","T")} for r in predictions],["sample_id","status","error","T"])
    write_csv(test_out/"test_feature_provenance.csv",provenance,["sample_id","source_sha256","path"])
    write_csv(test_out/"viterbi_paths.csv",paths,["sample_id","predicted_label","frame_index","time_seconds","state_0_based","viterbi_log_score"])
    write_csv(test_out/"viterbi_status.csv",viterbi_status,["sample_id","status","T","predicted_label","path_score","error"])
    matrix=np.array([[sum(r["status"]=="ok" and r["true_label"]==true and r["predicted_label"]==guess for r in predictions) for guess in LABELS] for true in LABELS])
    write_csv(test_out/"confusion_matrix.csv",[{"true_label":label,**{f"pred_{x}":int(matrix[i,j]) for j,x in enumerate(LABELS)},
                                                "failed":sum(r["true_label"]==label and r["status"]!="ok" for r in predictions)} for i,label in enumerate(LABELS)],
              ["true_label",*[f"pred_{x}" for x in LABELS],"failed"])
    fig,ax=plt.subplots(figsize=(5,4))
    ax.imshow(matrix,cmap="Blues",vmin=0,vmax=14)
    for i in range(5):
        for j in range(5): ax.text(j,i,str(matrix[i,j]),ha="center",va="center",color="white" if matrix[i,j]>7 else "black")
    ax.set(xticks=range(5),yticks=range(5),xticklabels=list(LABELS),yticklabels=list(LABELS),xlabel="Predicted",ylabel="True",title="Locked final model | official test")
    fig.tight_layout();fig.savefig(test_out/"figures/confusion_matrix.png",dpi=220);plt.close(fig)
    per_class={label:{"support":14,"correct":int(matrix[i,i]),"failed":sum(r["true_label"]==label and r["status"]!="ok" for r in predictions),
                      "recall":int(matrix[i,i])/14,"precision":int(matrix[i,i])/int(matrix[:,i].sum()) if int(matrix[:,i].sum()) else 0.0}
               for i,label in enumerate(LABELS)}
    correct={label:per_class[label]["correct"] for label in LABELS}
    errors={label:14-correct[label] for label in LABELS}
    offdiag={(LABELS[i],LABELS[j]):int(matrix[i,j]) for i in range(5) for j in range(5) if i!=j}
    max_confusion=max(offdiag.values())
    metrics={"n_expected":70,"n_total":len(predictions),"n_success":sum(r["status"]=="ok" for r in predictions),
             "n_failed":sum(r["status"]!="ok" for r in predictions),"n_correct":sum(r["correct"] for r in predictions),
             "n_incorrect":70-sum(r["correct"] for r in predictions),"accuracy":sum(r["correct"] for r in predictions)/70,
             "per_class":per_class,"best_correct_labels":[k for k,v in correct.items() if v==max(correct.values())],
             "most_errors_labels":[k for k,v in errors.items() if v==max(errors.values())],
             "largest_directed_confusions":[{"true":a,"predicted":b,"count":n} for (a,b),n in offdiag.items() if n==max_confusion] if max_confusion else [],
             "failure_policy":"failed test WAV counts incorrect in denominator 70; confusion sum equals n_success",
             "lock_sha256":lock_hash,"bundle_sha256":bundle_hash,"selected":lock["selected"],
             "viterbi_selected":chosen,"viterbi_success":sum(r["status"]=="ok" for r in viterbi_status),
             "elapsed_seconds":time.perf_counter()-start}
    write_json(test_out/"test_metrics.json",metrics)
    write_json(test_out/"timing.json",{"elapsed_seconds":metrics["elapsed_seconds"],"workers":1,"fit_calls":0})
    if int(matrix.sum())+metrics["n_failed"]!=70 or int(np.trace(matrix))!=metrics["n_correct"]:
        raise ValueError("test denominator/confusion mismatch")
    log.info("test correct=%d/70 failed=%d Viterbi=%d/5",metrics["n_correct"],metrics["n_failed"],metrics["viterbi_success"])
    return metrics


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id",default="final_20261208")
    args=parser.parse_args();root=args.project_root.resolve()
    metrics=run(root,root/"results/bt3/stage05_06"/args.run_id)
    print(json.dumps({k:metrics[k] for k in ("n_correct","n_expected","n_failed","viterbi_success")},indent=2))


if __name__=="__main__":main()

"""Run train-only BT3 Stage 02 endpoint and sequence MFCC study."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import platform
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import matplotlib
import yaml

from assignments.bt3.stage01.analysis import read_pcm, write_csv, write_json
from .pipeline import cache_key, mel_bank, process
from .plots import endpoint_plot, feature_panels, overview, scatter


def select_samples(rows: list[dict], stage01: Path) -> list[dict]:
    """Choose examples using Stage01 raw metadata before viewing endpoints."""
    raw = {r["sample_id"]: r for r in csv.DictReader((stage01/"dataset_metadata.csv").open(encoding="utf-8"))}
    quality = {r["file_path"]: r for r in csv.DictReader((stage01/"audio_quality.csv").open(encoding="utf-8"))}
    flagged = {r["file_path"] for r in csv.DictReader((stage01/"dataset_issues.csv").open(encoding="utf-8"))}
    chosen: dict[str, str] = {}
    for label in "aeiou":
        candidate = sorted((r for r in rows if r["label"] == label), key=lambda r:r["speaker_id"])[0]
        chosen[candidate["sample_id"]] = f"representative /{label}/"
    for name, key, reverse in (("shortest",lambda r:float(raw[r["sample_id"]]["duration_seconds"]),False),
                               ("longest",lambda r:float(raw[r["sample_id"]]["duration_seconds"]),True),
                               ("lowest_rms",lambda r:float(quality[r["path"]]["rms"]),False),
                               ("highest_rms",lambda r:float(quality[r["path"]]["rms"]),True)):
        r=sorted(rows,key=key,reverse=reverse)[0]
        chosen[r["sample_id"]]=chosen.get(r["sample_id"], "")+f" {name}"
    for r in rows:
        if r["path"] in flagged:
            chosen[r["sample_id"]]=chosen.get(r["sample_id"], "")+" Stage01_flag"
            if sum("Stage01_flag" in v for v in chosen.values()) >= 4:
                break
    return [{"sample_id":k,"reason":v.strip()} for k,v in chosen.items()]


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id",default=None)
    args=parser.parse_args(argv)
    root=args.project_root.resolve()
    config_path=Path(__file__).with_name("config.yaml")
    cfg=yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_id=args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out=root/"results"/"bt3"/"stage02"/run_id
    out.mkdir(parents=True,exist_ok=False)
    (out/"figures").mkdir(); (out/"cache").mkdir()
    logging.basicConfig(level=logging.INFO,handlers=[logging.FileHandler(out/"run.log",encoding="utf-8"),logging.StreamHandler()],format="%(asctime)s %(levelname)s %(message)s")
    log=logging.getLogger(__name__)
    shutil.copyfile(config_path,out/"config.yaml")
    (out/"environment.txt").write_text(f"Python {platform.python_version()}\nNumPy {np.__version__}\nSciPy {scipy.__version__}\nMatplotlib {matplotlib.__version__}\nPyYAML {yaml.__version__}\n",encoding="utf-8")
    with (root/"configs/vowel_split.csv").open(encoding="utf-8-sig",newline="") as f:
        manifest=list(csv.DictReader(f))
    shutil.copyfile(root/"configs/vowel_split.csv",out/"split_manifest.csv")
    train=[r for r in manifest if r["official_split"]=="train"]
    test=[r for r in manifest if r["official_split"]=="test"]
    if len(train)!=140 or len(test)!=70 or {r["speaker_id"] for r in train}&{r["speaker_id"] for r in test}:
        raise ValueError("official split count/overlap changed")
    stage01=root/"results/bt3/stage01"
    selection=select_samples(train,stage01)
    write_csv(out/"sample_selection.csv",selection,["sample_id","reason"])
    chosen={r["sample_id"] for r in selection}
    original_hash={r["sample_id"]:r["sha256"] for r in csv.DictReader((stage01/"dataset_metadata.csv").open(encoding="utf-8"))}
    bank=mel_bank(cfg)
    rows=[]; cache=[]; points=defaultdict(list)
    rng=np.random.default_rng(cfg["seed"])
    for source in train:
        sid=source["sample_id"]; path=root/source["path"]
        row={"sample_id":sid,"file_path":source["path"],"speaker_id":source["speaker_id"],"label":source["label"],"status":"error","reason":""}
        try:
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            if sha!=original_hash.get(sid):
                raise ValueError("source SHA-256 differs from Stage01")
            ep,variants=process(path,sha,cfg,bank)
            raw,rate,_,_=read_pcm(path)
            row.update(raw_seconds=len(raw)/rate,raw_start=ep["raw_start"],raw_end=ep["raw_end"],full_start=ep["full_start"],full_end=ep["full_end"],stable_start=ep["stable_start"],stable_end=ep["stable_end"],
                       raw_start_seconds=ep["raw_start"]/rate,raw_end_seconds=ep["raw_end"]/rate,
                       full_start_seconds=ep["full_start"]/rate,full_end_seconds=ep["full_end"]/rate,
                       stable_start_seconds=ep["stable_start"]/rate,stable_end_seconds=ep["stable_end"]/rate,
                       speech_seconds=(ep["raw_end"]-ep["raw_start"])/rate,speech_raw_ratio=(ep["raw_end"]-ep["raw_start"])/len(raw),threshold_rms=ep["threshold_rms"],noise_rms=ep["noise_rms"],reference_rms=ep["reference_rms"],
                       full_frames=len(variants["full_speech"]["static"]),stable_frames=len(variants["stable_third"]["static"]),status="ok",reason="")
            for region,feat in variants.items():
                if not np.isfinite(feat["D39"]).all():
                    raise ValueError(f"nonfinite {region} feature")
                key=cache_key(sha,region,cfg)
                np.savez_compressed(out/"cache"/f"{key}.npz",**feat,sample_id=sid,region=region,offset=ep["full_start" if region=="full_speech" else "stable_start"])
                cache.append({"sample_id":sid,"region":region,"key":key,"frames":len(feat["static"]),"status":"ok"})
            full=variants["full_speech"]["static"]
            picks=rng.choice(len(full),size=min(cfg["scatter_frames_per_file"],len(full)),replace=False)
            points[source["label"]].append(full[picks])
            if sid in chosen:
                stem=sid.replace("/","_")
                endpoint_plot(path,ep,cfg,out/"figures"/f"endpoint_{stem}.png",sid)
                feature_panels(variants["full_speech"],out/"figures"/f"mfcc_{stem}.png",f"{sid}: full_speech")
        except Exception as exc:
            row["status"]="error";row["reason"]=f"{type(exc).__name__}: {exc}"
            log.error("%s: %s",sid,row["reason"])
        rows.append(row)
    columns=["sample_id","file_path","speaker_id","label","status","reason","raw_seconds","raw_start","raw_end","full_start","full_end","stable_start","stable_end","raw_start_seconds","raw_end_seconds","full_start_seconds","full_end_seconds","stable_start_seconds","stable_end_seconds","speech_seconds","speech_raw_ratio","threshold_rms","noise_rms","reference_rms","full_frames","stable_frames"]
    write_csv(out/"train_sequences.csv",rows,columns)
    region_rows=[]
    for r in rows:
        for region,prefix,field in (("full_speech","full","full_frames"),("stable_third","stable","stable_frames")):
            start,end=r.get(f"{prefix}_start",""),r.get(f"{prefix}_end","")
            region_rows.append({"sample_id":r["sample_id"],"label":r["label"],"region":region,"status":r["status"],"reason":r["reason"],
                                "start_sample":start,"end_sample":end,"duration_seconds":(end-start)/cfg["sample_rate"] if start!="" else "",
                                "frames":r.get(field,""),"T_lt_5":r.get(field,999)<5,"T_lt_9":r.get(field,999)<9})
    write_csv(out/"region_sequences.csv",region_rows,["sample_id","label","region","status","reason","start_sample","end_sample","duration_seconds","frames","T_lt_5","T_lt_9"])
    write_csv(out/"cache_index.csv",cache,["sample_id","region","key","frames","status"])
    overview(rows,out/"figures"/"overview.png")
    scatter({k:np.vstack(v) for k,v in points.items()},out/"figures"/"scatter_c1_c2.png")
    summary={"n_expected":140,"n_total":len(rows),"n_success":sum(r["status"]=="ok" for r in rows),"n_failed":sum(r["status"]!="ok" for r in rows),"test_features":0,"seed":cfg["seed"],"regions":{}}
    good=[r for r in rows if r["status"]=="ok"]
    for name,field in (("full_speech","full_frames"),("stable_third","stable_frames")):
        a=np.array([r[field] for r in good],dtype=float)
        summary["regions"][name]={"min":float(a.min()),"median":float(np.median(a)),"mean":float(a.mean()),"max":float(a.max()),"p5":float(np.percentile(a,5)),"p95":float(np.percentile(a,95)),"T_lt_5":int(sum(a<5)),"T_lt_9":int(sum(a<9))}
    for field in ("speech_seconds","speech_raw_ratio"):
        a=np.array([r[field] for r in good],dtype=float)
        summary[field]={"min":float(a.min()),"median":float(np.median(a)),"mean":float(a.mean()),"max":float(a.max()),"p5":float(np.percentile(a,5)),"p95":float(np.percentile(a,95))}
    summary["by_label"]={}
    for label in "aeiou":
        group=[r for r in good if r["label"]==label]
        summary["by_label"][label]={"n":len(group),"speech_ratio_median":float(np.median([r["speech_raw_ratio"] for r in group])),
                                    "full_frames_median":float(np.median([r["full_frames"] for r in group])),
                                    "stable_frames_median":float(np.median([r["stable_frames"] for r in group])),
                                    "stable_T_lt_9":sum(r["stable_frames"]<9 for r in group)}
    summary["figures"]=len(list((out/"figures").glob("*.png")))
    write_json(out/"summary.json",summary)
    summary_rows=[]
    for label in ("all",*"aeiou"):
        group=good if label=="all" else [r for r in good if r["label"]==label]
        for region,field in (("full_speech","full_frames"),("stable_third","stable_frames")):
            values=np.array([r[field] for r in group],dtype=float)
            summary_rows.append({"label":label,"region":region,"n":len(group),"min_frames":int(values.min()),
                                 "median_frames":float(np.median(values)),"mean_frames":float(values.mean()),
                                 "max_frames":int(values.max()),"p5_frames":float(np.percentile(values,5)),
                                 "p95_frames":float(np.percentile(values,95)),"T_lt_5":int(sum(values<5)),"T_lt_9":int(sum(values<9))})
    write_csv(out/"summary.csv",summary_rows,list(summary_rows[0]))
    log.info("run=%s success=%d failed=%d figures=%d",run_id,summary["n_success"],summary["n_failed"],summary["figures"])
    print(out)
    return 0 if summary["n_failed"]==0 else 2


if __name__=="__main__":
    sys.exit(main())

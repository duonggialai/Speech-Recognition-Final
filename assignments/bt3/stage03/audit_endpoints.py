"""Render fixed train endpoint extremes for human review without retuning."""
from pathlib import Path
import csv
import yaml
from assignments.bt3.stage01.analysis import read_pcm
from assignments.bt3.stage02.pipeline import endpoint
from assignments.bt3.stage02.plots import endpoint_plot


def main() -> None:
    root=Path(__file__).resolve().parents[3]
    stage2=root/"results/bt3/stage02/stage02_v2_20261207"
    out=root/"results/bt3/stage03/stage03_final_20261207/figures"
    cfg=yaml.safe_load((stage2/"config.yaml").read_text(encoding="utf-8"))
    rows=list(csv.DictReader((stage2/"train_sequences.csv").open(encoding="utf-8")))
    for kind,row in (("lowest_ratio",min(rows,key=lambda r:float(r["speech_raw_ratio"]))),
                     ("highest_ratio",max(rows,key=lambda r:float(r["speech_raw_ratio"])))):
        path=root/row["file_path"]
        samples,_,_,_=read_pcm(path)
        ep=endpoint(samples[:,0],cfg)
        endpoint_plot(path,ep,cfg,out/f"endpoint_{kind}.png",f'{row["sample_id"]} {kind}')
        print(kind,row["sample_id"],row["speech_raw_ratio"])


if __name__=="__main__":main()

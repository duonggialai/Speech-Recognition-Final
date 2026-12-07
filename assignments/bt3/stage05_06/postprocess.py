"""Create presentation figures from saved Stage05/06 tables, without fitting models."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from assignments.bt3.stage01.analysis import write_csv


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def run(out: Path) -> None:
    cv=out/"cv"
    summary=rows(cv/"grid_summary.csv")
    for d in (13,26,39):
        group={(int(r["states"]),int(r["mixtures"])):r for r in summary if int(r["dimensions"])==d}
        matrix=np.array([[int(group[s,m]["n_correct"]) for m in (1,2,3)] for s in (3,4,5)])
        fig,ax=plt.subplots(figsize=(5,4))
        ax.imshow(matrix,cmap="Blues",vmin=105,vmax=140)
        for i,s in enumerate((3,4,5)):
            for j,m in enumerate((1,2,3)):
                ax.text(j,i,f'{matrix[i,j]}/140'+("*" if group[s,m]["model_selection_eligible"]=="False" else ""),
                        ha="center",va="center",color="white" if matrix[i,j]>=124 else "black")
        ax.set(xticks=range(3),xticklabels=(1,2,3),yticks=range(3),yticklabels=(3,4,5),
               xlabel="Mixtures",ylabel="States",title=f"D{d} | OOF correct / 140 (* ineligible)")
        fig.tight_layout();fig.savefig(cv/"figures"/f"grid_heatmap_D{d}.png",dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    colors={"13":"#2678b2","26":"#e27a2c","39":"#468b52"}
    for d in ("13","26","39"):
        group=[r for r in summary if r["dimensions"]==d and r["accuracy"]]
        ax.scatter([int(r["free_parameters"]) for r in group],[100*float(r["accuracy"]) for r in group],
                   s=[max(30,float(r["fit_seconds"])*.5) for r in group],color=colors[d],alpha=.65,label=f"D{d}")
        for r in group:
            if r["model_selection_eligible"]=="False":
                ax.text(int(r["free_parameters"]),100*float(r["accuracy"]),"×",ha="center",va="center",fontsize=13)
    ax.set(xlabel="Free parameters (emission + learned transitions)",ylabel="OOF accuracy (%)",
           title="Stage05 train CV: accuracy, complexity and fit time (marker area)")
    ax.legend();fig.tight_layout();fig.savefig(cv/"figures/tradeoff.png",dpi=200);plt.close(fig)
    ranking=rows(cv/"grid_ranking.csv")
    if len(ranking)>1:
        pred=rows(cv/"grid_predictions.csv")
        a,b=ranking[:2]
        def candidate(r,selection):
            return all(r[k]==selection[k] for k in ("dimensions","states","mixtures"))
        first={r["sample_id"]:r for r in pred if candidate(r,a)}
        second={r["sample_id"]:r for r in pred if candidate(r,b)}
        paired=[]
        for sid in sorted(first):
            x,y=first[sid],second[sid]
            paired.append({"sample_id":sid,"speaker_id":x["speaker_id"],"true_label":x["true_label"],
                           "best_predicted":x["predicted_label"],"runner_predicted":y["predicted_label"],
                           "best_correct":x["correct"],"runner_correct":y["correct"],"T":x["T"]})
        write_csv(cv/"top_two_paired.csv",paired,list(paired[0]))
    history_path=out/"retrain/em_history.csv"
    if history_path.exists():
        history=rows(history_path)
        fig,axes=plt.subplots(2,3,figsize=(12,7))
        for label,ax in zip("aeiou",axes.flat):
            group=[r for r in history if r["label"]==label]
            ax.plot([int(r["iteration"]) for r in group],[float(r["log_likelihood"]) for r in group],color="#246c9b")
            ax.set(title=f"/{label}/ | 28 train WAV",xlabel="EM iteration",ylabel="Raw train log likelihood")
        axes.flat[-1].axis("off")
        fig.tight_layout();fig.savefig(out/"retrain/figures/em_final_five_panel.png",dpi=200);plt.close(fig)
    metrics_path=out/"test/test_metrics.json"
    if metrics_path.exists():
        metrics=json.loads(metrics_path.read_text(encoding="utf-8"))
        confusion=rows(out/"test/confusion_matrix.csv")
        labels="aeiou"
        matrix=np.array([[int(next(r for r in confusion if r["true_label"]==true)[f"pred_{pred}"]) for pred in labels] for true in labels])
        fig,ax=plt.subplots(figsize=(6,5))
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=14)
        top={(r["true"],r["predicted"]) for r in metrics["largest_directed_confusions"]}
        for i,true in enumerate(labels):
            for j,pred in enumerate(labels):
                ax.text(j,i,str(matrix[i,j]),ha="center",va="center",color="white" if matrix[i,j]>7 else "black")
                if (true,pred) in top:
                    ax.add_patch(plt.Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor="#d3262e",lw=2.5))
        ax.set(xticks=range(5),yticks=range(5),xticklabels=list(labels),yticklabels=list(labels),
               xlabel="Dự đoán",ylabel="Nhãn thật",title=f"Test chính thức: {metrics['n_correct']}/70 đúng")
        for label,tick in zip(labels,ax.get_yticklabels()):
            if label in metrics["most_errors_labels"]: tick.set_color("#c7501e")
            elif label in metrics["best_correct_labels"]: tick.set_color("#287a42")
        fig.text(.5,.01,"Hàng cam: nhiều lỗi nhất; hàng xanh: đúng nhiều nhất; viền đỏ: cặp nhầm lớn nhất",ha="center",fontsize=8)
        fig.tight_layout(rect=(0,.03,1,1));fig.savefig(out/"test/figures/confusion_highlight.png",dpi=220);plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument("--run-id",default="final_20261208")
    args=parser.parse_args()
    run(args.project_root.resolve()/"results/bt3/stage05_06"/args.run_id)


if __name__=="__main__":main()

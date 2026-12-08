"""Render descriptive figures from frozen Stage08 CSV outputs."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import OUT, SOURCE, LABELS, json_write, read, result, sha, write


def save(fig,name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT/"figures"/name,dpi=190)
    plt.close(fig)


def main() -> None:
    figures=OUT/"figures";figures.mkdir(exist_ok=True)
    contrast=read(OUT/"contrasts.csv")
    fig,ax=plt.subplots(figsize=(10,4.5))
    names=[r["comparison"] for r in contrast]
    color=[{"13":"#3678aa","26":"#db8239","39":"#5b9465"}[r["D"]] for r in contrast]
    bars=ax.bar(names,[int(r["correct_140"]) for r in contrast],color=color)
    ax.bar_label(bars,padding=2,fontsize=8)
    ax.set(ylabel="Đúng / 140 OOF train",title="Đối chứng từng trục D/S/M; cùng 4 fold speaker",ylim=(115,137))
    ax.tick_params(axis="x",rotation=40)
    save(fig,"controlled_grid_contrasts.png")
    speaker=read(OUT/"speaker_sensitivity.csv")
    selected=[r for r in speaker if (r["D"],r["S"],r["M"])==("26","5","1")]
    fig,ax=plt.subplots(figsize=(10,4))
    ax.bar([r["removed_speaker"] for r in selected],
           [int(r["correct_135"]) for r in selected],
           color=["#d0793d" if r["removed_speaker"]=="24FTL" else "#397da6" for r in selected])
    ax.set(ylabel="D26/S5/M1 đúng / 135",title="Bỏ 1 speaker khỏi OOF: vẫn đứng riêng đầu 28/28 lần; không retrain",ylim=(126,132))
    ax.tick_params(axis="x",rotation=60,labelsize=8)
    save(fig,"speaker_sensitivity.png")
    learning=read(OUT/"learning_curves.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for axis,split in zip(axes,("train","validation")):
        for mixture,col in (("1","#2775a8"),("3","#ce723c")):
            group=[r for r in learning if r["M"]==mixture]
            for n in (7,14,21):
                values=[float(r[f"{split}_accuracy"]) for r in group if int(r["n_speakers"])==n]
                axis.scatter([n]*len(values),values,color=col,alpha=.28,s=22)
            axis.plot((7,14,21),[np.mean([float(r[f"{split}_accuracy"]) for r in group if int(r["n_speakers"])==n]) for n in (7,14,21)],
                      marker="o",color=col,label=f"D26/S5/M{mixture}")
        axis.set(title=split,xlabel="Speaker fit / fold",xticks=(7,14,21),ylabel="Accuracy" if split=="train" else "")
        axis.legend(fontsize=8)
    fig.suptitle("Learning curves: cùng 7 speaker validation/fold, tập fit lồng nhau")
    save(fig,"learning_curves.png")
    init=read(OUT/"initialization.csv")
    base=read(SOURCE/"cv/grid_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,d in zip(axes,("26","39")):
        values=[sum(int(r["validation_correct"]) for r in init if r["D"]==d and r["seed"]==seed) for seed in ("17","42","2026")]
        ax.bar(("17","42","2026"),values,color="#5989aa")
        baseline=next(int(r["n_correct"]) for r in base if (r["dimensions"],r["states"],r["mixtures"])==(d,"5","3"))
        ax.axhline(baseline,color="#b95632",ls="--",label=f"C0 baseline {baseline}/140")
        ax.set(title=f"D{d}/S5/M3 K-means init",xlabel="K-means seed",ylabel="Đúng / 140 OOF" if d=="26" else "",ylim=(119,132))
        ax.legend(fontsize=8,loc="lower left")
    fig.suptitle("Ba seed cố định; không chọn seed theo validation")
    save(fig,"initialization_seeds.png")
    gmm=read(OUT/"equal_budget.csv")
    hmm=next(r for r in base if (r["dimensions"],r["states"],r["mixtures"])==("26","5","1"))
    gmm_prediction={r["sample_id"]:r for r in read(OUT/"equal_budget_predictions.csv")}
    hmm_prediction={r["sample_id"]:r for r in read(SOURCE/"cv/grid_predictions.csv")
                    if (r["dimensions"],r["states"],r["mixtures"])==("26","5","1")}
    paired=[]
    for sid in sorted(hmm_prediction):
        a=hmm_prediction[sid];b=gmm_prediction[sid]
        ar=result({label:float(a[f"score_{label}"]) for label in LABELS},a["true_label"])
        paired.append({"sample_id":sid,"speaker_id":a["speaker_id"],"fold":a["fold"],
                       "true_label":a["true_label"],"T":a["T"],"hmm_predicted":a["predicted_label"],
                       "gmm_predicted":b["predicted_label"],"hmm_correct":a["correct"],"gmm_correct":b["correct"],
                       "hmm_true_rank":ar["true_rank"],"gmm_true_rank":b["true_rank"],
                       "hmm_true_margin_per_frame":ar["true_margin"]/int(a["T"]),
                       "gmm_true_margin_per_frame":float(b["true_margin"])/int(b["T"]) if b["status"]=="ok" else "",
                       "changed_label":int(a["predicted_label"]!=b["predicted_label"]),
                       "hmm_only_correct":int(a["correct"]=="1" and b["correct"]==0),
                       "gmm_only_correct":int(a["correct"]=="0" and b["correct"]==1)})
    write(OUT/"equal_budget_paired.csv",paired)
    fig,ax=plt.subplots(figsize=(6,4))
    values=(int(hmm["n_correct"]),sum(int(r["n_correct"]) for r in gmm))
    bars=ax.bar(("HMM S5/M1","GMM K5"),values,color=("#2f759c","#d0793d"))
    ax.bar_label(bars,padding=3)
    ax.set(ylabel="Đúng / 140 OOF",title="Cùng D26, 5 Gaussian và 264 tham số/HMM hay GMM",ylim=(0,140))
    save(fig,"equal_budget_hmm_gmm.png")
    order=read(OUT/"order_sensitivity.csv")
    fig,ax=plt.subplots(figsize=(9,4))
    transformations=("original","reverse","shuffle_17","shuffle_42","shuffle_2026")
    for d,col in (("13","#3678aa"),("26","#db8239")):
        group={r["transformation"]:r for r in order if r["D"]==d}
        ax.plot(transformations,[int(group[k]["n_correct"]) for k in transformations],marker="o",label=f"HMM D{d}",color=col)
    ax.set(ylabel="Đúng / 140 OOF",title="Đảo/xáo thứ tự các vector frame; không tính lại delta")
    ax.legend();ax.tick_params(axis="x",rotation=20)
    save(fig,"order_sensitivity.png")
    prefix=read(OUT/"error_forward_prefix.csv")
    decomposition=read(OUT/"error_decomposition.csv")
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for col,row in enumerate(decomposition):
        sid=row["sample_id"]
        points=[r for r in prefix if r["sample_id"]==sid]
        a=axes[0,col]
        a.plot([float(r["time_seconds"]) for r in points],[float(r["delta_pred_minus_true"]) for r in points],color="#b75236")
        a.axhline(0,color="black",lw=.7)
        a.set(title=sid,xlabel="Giây WAV gốc",ylabel="Δ Forward tích lũy" if col==0 else "")
        b=axes[1,col]
        nums=(float(row["static"]),float(row["delta"]),float(row["start"])+float(row["transition"]),float(row["marginal_gain_difference"]))
        bars=b.bar(("static","delta","start+trans","marginal"),nums,color=("#2b759d","#5b9e79","#d7a34a","#9a6eb1"))
        b.axhline(0,color="black",lw=.7);b.tick_params(axis="x",rotation=28,labelsize=8)
        b.set(ylabel="Đóng góp gap pred − true" if col==0 else "")
    fig.suptitle("Ba lỗi test: tiến trình Forward và phân rã điểm của bundle đã khóa")
    save(fig,"three_errors_score_mechanism.png")
    json_write(OUT/"FIGURE_SHA256.json",{"figures":{p.name:sha(p) for p in sorted(figures.glob("*.png"))}})
    print("plots complete",len(list(figures.glob("*.png"))))


if __name__=="__main__":main()

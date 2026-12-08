"""Describe three locked test mistakes with original bundle scores only."""
from __future__ import annotations

import json
import math
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from assignments.bt3.stage01.analysis import read_pcm
from assignments.bt3.stage02.pipeline import mel_bank, process
from .common import ROOT, OUT, SOURCE, LABELS, fold_rows, json_write, read, sequences, setup, sha, verify_sources, write

ERRORS=("test/35MMQ/a","test/42FQT/e","test/42FQT/i")


def path_parts(model, x: np.ndarray) -> dict:
    path_score,path=model.decode(x,algorithm="viterbi")
    means=model.means_[:,0,:]
    covars=model.covars_[:,0,:]
    mu=means[path]
    var=covars[path]
    ll=-.5*(np.log(2*np.pi*var)+(x-mu)**2/var)
    start=float(np.log(model.startprob_[path[0]]))
    transitions=float(np.sum(np.log(model.transmat_[path[:-1],path[1:]])))
    static=float(ll[:,:13].sum())
    delta=float(ll[:,13:26].sum())
    total=start+transitions+static+delta
    if abs(total-path_score)>1e-5:
        raise ValueError(f"Viterbi decomposition mismatch {total-path_score}")
    if not np.allclose(ll.sum(axis=1),model._compute_log_likelihood(x)[np.arange(len(x)),path],atol=1e-7):
        raise ValueError("emission decomposition mismatch")
    forward=float(model.score(x))
    if forward+1e-6<path_score:
        raise ValueError("Forward less than Viterbi")
    return {"forward":forward,"viterbi":float(path_score),"start":start,"transition":transitions,
            "static":static,"delta":delta,"marginal_gain":forward-float(path_score),"path":path}


def main() -> None:
    started=time.perf_counter();setup();verify_sources()
    bundle=joblib.load(SOURCE/"retrain/final_bundle.joblib")
    models=bundle["models"]
    if set(models)!=set(LABELS):raise ValueError("final bundle class inventory")
    cfg=yaml.safe_load((SOURCE/"cv/stage02_config.yaml").read_text(encoding="utf-8"))
    provenance={r["sample_id"]:r["source_sha256"] for r in read(SOURCE/"test/test_feature_provenance.csv")}
    predictions={r["sample_id"]:r for r in read(SOURCE/"test/test_predictions.csv")}
    if len(predictions)!=70:raise ValueError("test prediction coverage")
    rank_rows=[]
    for row in predictions.values():
        ordered=sorted(LABELS,key=lambda label:float(row[f"score_{label}"]),reverse=True)
        rank_rows.append({"sample_id":row["sample_id"],"true_label":row["true_label"],
                          "predicted_label":row["predicted_label"],"correct":row["correct"],
                          "true_rank":ordered.index(row["true_label"])+1,
                          "top1_minus_true":float(row[f"score_{ordered[0]}"])-float(row[f"score_{row['true_label']}"])})
    if sum(r["correct"]=="1" for r in rank_rows)!=67 or max(r["true_rank"] for r in rank_rows)!=2:
        raise ValueError("saved test rank/accuracy differs from locked report")
    write(OUT/"test_ranks_descriptive.csv",rank_rows)
    controls=[];decompositions=[];prefix=[];segments=[];acoustic=[];plot_checks=[]
    train_rows=fold_rows();train=sequences(26,train_rows)
    class_reference={}
    for label in LABELS:
        group=[train[r["sample_id"]] for r in train_rows if r["label"]==label]
        class_reference[label]={"c0_mean":np.array([x[:,0].mean() for x in group]),
                                "delta_rms":np.array([np.sqrt(np.mean(x[:,13:]**2)) for x in group])}
    figure_dir=OUT/"figures";figure_dir.mkdir(exist_ok=True)
    for sid in ERRORS:
        saved=predictions[sid]
        true=saved["true_label"];pred=saved["predicted_label"]
        if saved["correct"]!="0" or (true,pred) not in (("a","o"),("e","o"),("i","u")):
            raise ValueError("error identity changed")
        rank=sorted(LABELS,key=lambda k:float(saved[f"score_{k}"]),reverse=True).index(true)+1
        if rank!=2:raise ValueError("true test class rank differs from 2")
        candidates=[r for r in predictions.values() if r["true_label"]==true and r["correct"]=="1"]
        control=min(candidates,key=lambda r:(abs(int(r["T"])-int(saved["T"])),r["sample_id"]))
        controls.append({"error_sample_id":sid,"error_T":saved["T"],"control_sample_id":control["sample_id"],
                         "control_T":control["T"],"absolute_T_difference":abs(int(saved["T"])-int(control["T"])),
                         "rule":"correct same true label, closest T, then sample_id"})
        for kind,row in (("error",saved),("control",control)):
            target=row["sample_id"]
            wav=ROOT/row["path"]
            if sha(wav)!=provenance[target]:raise ValueError(f"test WAV provenance differs: {target}")
            ep,variants=process(wav,provenance[target],cfg,mel_bank(cfg))
            x=variants["full_speech"]["D26"].astype(float)
            times=variants["full_speech"]["times"]
            raw,sr,_,_=read_pcm(wav)
            if len(x)!=int(row["T"]) or ep["full_start"]!=int(row["full_start"]) or ep["full_end"]!=int(row["full_end"]):
                raise ValueError("locked endpoint/T mismatch")
            waveform=raw[:,0]
            item={"error_sample_id":sid,"sample_id":target,"kind":kind,"true_label":true,"competing_label":pred,
                  "T":len(x),"wav_duration_seconds":len(waveform)/sr,"full_start":ep["full_start"],"full_end":ep["full_end"],
                  "full_fraction":(ep["full_end"]-ep["full_start"])/len(waveform),
                  "wav_rms":float(np.sqrt(np.mean(waveform**2))),"wav_peak":float(np.max(np.abs(waveform))),
                  "near_integer_clipping_samples":int(np.sum(np.abs(waveform)>=32766/32768)),
                  "c0_mean":float(x[:,0].mean()),"delta_rms":float(np.sqrt(np.mean(x[:,13:]**2)))}
            item.update({f"{feature}_robust_z_vs_{label}":"" for label in LABELS for feature in ("c0_mean","delta_rms")})
            for label in (true,pred):
                for feature in ("c0_mean","delta_rms"):
                    reference=class_reference[label][feature]
                    median=float(np.median(reference));mad=float(np.median(np.abs(reference-median)))
                    item[f"{feature}_robust_z_vs_{label}"]=(item[feature]-median)/(1.4826*mad) if mad>0 else ""
            acoustic.append(item)
            if kind=="control":continue
            pred_parts=path_parts(models[pred],x)
            true_parts=path_parts(models[true],x)
            prefix_pred=np.array([models[pred].score(x[:t]) for t in range(1,len(x)+1)])
            prefix_true=np.array([models[true].score(x[:t]) for t in range(1,len(x)+1)])
            if not np.isclose(prefix_pred[-1],pred_parts["forward"],atol=1e-7) or not np.isclose(prefix_true[-1],true_parts["forward"],atol=1e-7):
                raise ValueError("prefix recurrence endpoint mismatch")
            gap=pred_parts["forward"]-true_parts["forward"]
            stored_gap=float(saved[f"score_{pred}"])-float(saved[f"score_{true}"])
            if abs(gap-stored_gap)>1e-6:raise ValueError("Forward gap differs from original prediction CSV")
            contribution={name:pred_parts[name]-true_parts[name] for name in ("static","delta","start","transition","marginal_gain")}
            reconstructed=sum(contribution.values())
            if abs(reconstructed-gap)>1e-5:raise ValueError("score decomposition sum mismatch")
            decompositions.append({"sample_id":sid,"true_label":true,"predicted_label":pred,"T":len(x),
                                   "true_rank":rank,"stored_forward_gap":stored_gap,"recomputed_forward_gap":gap,
                                   "viterbi_gap":pred_parts["viterbi"]-true_parts["viterbi"],
                                   "static":contribution["static"],"delta":contribution["delta"],
                                   "start":contribution["start"],"transition":contribution["transition"],
                                   "marginal_gain_difference":contribution["marginal_gain"],
                                   "reconstructed_gap":reconstructed,"absolute_sum_error":abs(reconstructed-stored_gap),
                                   "forward_pred":pred_parts["forward"],"forward_true":true_parts["forward"],
                                   "viterbi_pred":pred_parts["viterbi"],"viterbi_true":true_parts["viterbi"]})
            delta_curve=prefix_pred-prefix_true
            increments=np.diff(np.r_[0,delta_curve])
            for t,(a,b,value) in enumerate(zip(prefix_pred,prefix_true,delta_curve),1):
                prefix.append({"sample_id":sid,"frame":t,"time_seconds":float(times[t-1]),
                               "forward_pred_prefix":float(a),"forward_true_prefix":float(b),
                               "delta_pred_minus_true":float(value),"increment":float(increments[t-1])})
            for name,indices in zip(("first_third","middle_third","last_third"),np.array_split(np.arange(len(x)),3)):
                segments.append({"sample_id":sid,"segment":name,"start_frame":int(indices[0])+1,"end_frame":int(indices[-1])+1,
                                 "start_seconds":float(times[indices[0]]),"end_seconds":float(times[indices[-1]]),
                                 "sum_prefix_increments":float(increments[indices].sum()),
                                 "positive_frame_count":int(np.sum(increments[indices]>0)),
                                 "negative_frame_count":int(np.sum(increments[indices]<0))})
            # Column reserved for MFCC colorbar; all data axes retain the same x geometry.
            fig=plt.figure(figsize=(10,7),dpi=180)
            grid=fig.add_gridspec(3,2,width_ratios=(30,1),height_ratios=(1,1.15,.9))
            ax0=fig.add_subplot(grid[0,0]);ax1=fig.add_subplot(grid[1,0],sharex=ax0);ax2=fig.add_subplot(grid[2,0],sharex=ax0)
            cax=fig.add_subplot(grid[1,1])
            ax0.plot(np.arange(len(waveform))/sr,waveform,lw=.5,color="#266d9a")
            for edge in (ep["full_start"],ep["full_end"]):ax0.axvline(edge/sr,color="#b95b31",ls="--",lw=.8)
            image=ax1.imshow(x.T,origin="lower",aspect="auto",interpolation="nearest",
                             extent=(times[0]-.005,times[-1]+.005,-.5,25.5),cmap="viridis")
            ax1.axhline(12.5,color="white",ls="--",lw=.7)
            fig.colorbar(image,cax=cax,label="MFCC (a.u.)")
            ax2.plot(times,delta_curve,color="#ba4d2c",lw=1.5,label=f"L/{pred}/ − L/{true}/")
            ax2.axhline(0,color="black",lw=.7)
            for axis in (ax0,ax1,ax2):axis.set_xlim(0,len(waveform)/sr)
            plt.setp(ax0.get_xticklabels(),visible=False)
            plt.setp(ax1.get_xticklabels(),visible=False)
            ax0.set_ylabel("Biên độ WAV");ax1.set_ylabel("MFCC: tĩnh | delta");ax2.set_ylabel("Δ Forward tích lũy");ax2.set_xlabel("Giây theo WAV gốc; tâm frame")
            fig.suptitle(f"{sid}: /{true}/ → /{pred}/ | gap cuối {gap:.3f} | D26/S5/M1")
            fig.subplots_adjust(left=.12,right=.89,bottom=.10,top=.91,hspace=.10,wspace=.10)
            fig.canvas.draw()
            deviations=[max(axis.transData.transform((float(t),0))[0] for axis in (ax0,ax1,ax2))-
                        min(axis.transData.transform((float(t),0))[0] for axis in (ax0,ax1,ax2))
                        for t in (times[0],times[len(times)//2],times[-1])]
            if max(deviations)>=1:raise ValueError("forensic plot x alignment")
            figure=f"forward_{sid.replace('/','_')}.png"
            fig.savefig(figure_dir/figure,dpi=180);plt.close(fig)
            plot_checks.append({"sample_id":sid,"figure":figure,"max_x_pixel_deviation":max(deviations)})
    write(OUT/"error_controls.csv",controls)
    write(OUT/"error_decomposition.csv",decompositions)
    write(OUT/"error_forward_prefix.csv",prefix)
    write(OUT/"error_time_segments.csv",segments)
    write(OUT/"error_acoustic_descriptors.csv",acoustic)
    fig,axes=plt.subplots(1,3,figsize=(12,4),dpi=180)
    for axis,row in zip(axes,decompositions):
        labels=("static","delta","start+transition","marginal gain")
        numbers=(row["static"],row["delta"],row["start"]+row["transition"],row["marginal_gain_difference"])
        axis.barh(range(4),numbers,color=["#2979a9","#54a778","#e0a243","#a869a7"])
        axis.axvline(0,color="black",lw=.7);axis.set_yticks(range(4),labels);axis.invert_yaxis()
        axis.set_title(f'{row["sample_id"]}\nΣ = {row["reconstructed_gap"]:.2f}')
        axis.set_xlabel("Chênh điểm pred − true")
    fig.suptitle("Phân rã gap Forward: hai Viterbi path và phần cộng đường khác")
    fig.tight_layout();fig.savefig(figure_dir/"error_score_decomposition.png",dpi=180);plt.close(fig)
    verify_sources()
    json_write(OUT/"forensics_status.json",{"result":"complete","error_count":3,"control_count":3,
              "max_decomposition_error":max(r["absolute_sum_error"] for r in decompositions),
              "plot_checks":plot_checks,"seconds":time.perf_counter()-started})
    print("forensics complete",len(decompositions),len(prefix),flush=True)


if __name__=="__main__":main()

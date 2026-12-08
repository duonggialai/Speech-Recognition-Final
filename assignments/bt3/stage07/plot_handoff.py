"""Redraw locked BT3 figures from saved tables without fitting or scoring."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from assignments.bt3.stage01.analysis import read_pcm
from assignments.bt3.stage02.pipeline import mel_bank, process


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_original_hashes(run: Path, baseline: dict) -> None:
    for relative, digest in baseline["files"].items():
        if sha(run / relative) != digest:
            raise ValueError(f"original experimental artifact changed: {relative}")


def draw_viterbi(root: Path, run: Path, dest: Path, prediction: dict, path_rows: list[dict],
                 status: dict, feature_config: dict, source_sha: str) -> dict:
    sid = prediction["sample_id"]
    wav_path = root / prediction["path"]
    if sha(wav_path) != source_sha:
        raise ValueError(f"WAV differs from original test provenance: {sid}")
    samples, sr, _, _ = read_pcm(wav_path)
    endpoint, variants = process(wav_path, source_sha, feature_config, mel_bank(feature_config))
    feature = variants["full_speech"]
    mfcc = feature["D26"]
    times = feature["times"]
    ordered = sorted(path_rows, key=lambda r: int(r["frame_index"]))
    states = np.array([int(r["state_0_based"]) for r in ordered])
    stored_times = np.array([float(r["time_seconds"]) for r in ordered])
    if len(mfcc) != int(prediction["T"]) or len(states) != len(mfcc) or len(times) != len(states):
        raise ValueError(f"MFCC/path T mismatch: {sid}")
    if endpoint["full_start"] != int(prediction["full_start"]) or endpoint["full_end"] != int(prediction["full_end"]):
        raise ValueError(f"endpoint changed: {sid}")
    np.testing.assert_allclose(times, stored_times, rtol=0, atol=1e-12)
    if status["predicted_label"] != prediction["predicted_label"] or status["status"] != "ok":
        raise ValueError(f"saved prediction/path status mismatch: {sid}")
    if not np.isin(np.diff(states), [0, 1]).all() or states.min() < 0 or states.max() > 4:
        raise ValueError(f"invalid stored Viterbi path: {sid}")
    if sid == "test/42FQT/e" and (prediction["true_label"], prediction["predicted_label"]) != ("e", "o"):
        raise ValueError("selected error example was altered")

    duration = len(samples) / sr
    hop_seconds = feature_config["hop_samples"] / feature_config["sample_rate"]
    fig = plt.figure(figsize=(10, 7), dpi=200)
    grid = fig.add_gridspec(3, 2, width_ratios=(30, 1), height_ratios=(1, 1.25, .8))
    waveform = fig.add_subplot(grid[0, 0])
    coefficients = fig.add_subplot(grid[1, 0], sharex=waveform)
    state_axis = fig.add_subplot(grid[2, 0], sharex=waveform)
    color_axis = fig.add_subplot(grid[1, 1])
    waveform.plot(np.arange(len(samples)) / sr, samples[:, 0], color="#296995", lw=.55)
    waveform.set_ylabel("Biên độ WAV")
    waveform.axvline(endpoint["full_start"] / sr, color="#b85b38", ls="--", lw=.8)
    waveform.axvline(endpoint["full_end"] / sr, color="#b85b38", ls="--", lw=.8)
    image = coefficients.imshow(mfcc.T, origin="lower", aspect="auto", interpolation="nearest",
                                extent=(times[0] - hop_seconds / 2, times[-1] + hop_seconds / 2, -.5, 25.5),
                                cmap="viridis")
    coefficients.axhline(12.5, color="white", lw=.7, ls="--")
    coefficients.set(ylabel="MFCC: C0–C12 | ΔC0–ΔC12", yticks=(0, 12, 13, 25))
    fig.colorbar(image, cax=color_axis, label="Giá trị hệ số (a.u.)")
    state_axis.step(times, states, where="mid", color="#bd5a2a", lw=1.7)
    state_axis.set(xlabel="Thời gian trong WAV gốc (s); tâm frame", ylabel="State ẩn (0-based)",
                   yticks=range(5), ylim=(-.3, 4.3))
    for axis in (waveform, coefficients, state_axis):
        axis.set_xlim(0, duration)
    plt.setp(waveform.get_xticklabels(), visible=False)
    plt.setp(coefficients.get_xticklabels(), visible=False)
    correctness = "đúng" if prediction["correct"] == "1" else "sai"
    fig.suptitle(f"{sid} | thật /{prediction['true_label']}/ → dự đoán /{prediction['predicted_label']}/ ({correctness}) | D26/S5/M1", fontsize=12)
    fig.subplots_adjust(left=.11, right=.89, bottom=.10, top=.91, hspace=.10, wspace=.10)
    fig.canvas.draw()
    samples_t = [float(times[0]), float(times[len(times) // 2]), float(times[-1])]
    deviations = []
    pixel_positions = []
    for t in samples_t:
        x_positions = [float(axis.transData.transform((t, 0))[0]) for axis in (waveform, coefficients, state_axis)]
        pixel_positions.append(x_positions)
        deviations.append(max(x_positions) - min(x_positions))
    max_deviation = max(deviations)
    if max_deviation >= 1.0:
        raise ValueError(f"x alignment exceeds one pixel: {sid}: {max_deviation}")
    boxes = [axis.get_position().bounds for axis in (waveform, coefficients, state_axis)]
    if max(abs(box[0] - boxes[0][0]) for box in boxes) > 1e-9 or max(abs(box[2] - boxes[0][2]) for box in boxes) > 1e-9:
        raise ValueError(f"data axes widths/left edges differ: {sid}")
    output = dest / f"viterbi_aligned_{sid.replace('/', '_')}.png"
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return {"sample_id": sid, "source_wav_sha256": source_sha, "figure": output.name,
            "T": len(states), "full_start_sample": endpoint["full_start"],
            "first_center_seconds": float(times[0]), "last_center_seconds": float(times[-1]),
            "x_pixel_at_first_middle_last": pixel_positions,
            "max_x_pixel_deviation": max_deviation, "axes_left_width_bounds": boxes,
            "true_label": prediction["true_label"], "predicted_label": prediction["predicted_label"]}


def draw_tradeoff(run: Path, dest: Path) -> None:
    data = rows(run / "cv/grid_summary.csv")
    fig, axis = plt.subplots(figsize=(8, 5), dpi=200)
    palette = {"13": "#2678b2", "26": "#db7731", "39": "#42834e"}
    for dim in ("13", "26", "39"):
        group = [r for r in data if r["dimensions"] == dim]
        axis.scatter([int(r["free_parameters"]) for r in group],
                     [100 * float(r["accuracy"]) for r in group],
                     s=[max(35, .7 * float(r["fit_seconds"])) for r in group],
                     color=palette[dim], alpha=.7, label=f"D{dim}")
    winner = next(r for r in data if (r["dimensions"], r["states"], r["mixtures"]) == ("26", "5", "1"))
    axis.annotate("D26/S5/M1\n264/HMM", (int(winner["free_parameters"]), 100 * float(winner["accuracy"])),
                  xytext=(355, 93.8), arrowprops={"arrowstyle": "->", "color": "#333333"}, fontsize=9)
    axis.set(xlabel="Tham số tự do / HMM nguyên âm", ylabel="Accuracy OOF trên 140 WAV train (%)",
             title="Grid BT3: accuracy, độ phức tạp và thời gian fit")
    axis.legend(title="Số chiều")
    fig.text(.5, .015, "Hệ nhận dạng gồm 5 HMM: tổng tham số = 5 × trục x; diện tích điểm ∝ thời gian fit.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(dest / "tradeoff_per_hmm.png", dpi=200)
    plt.close(fig)


def draw_heatmaps(run: Path, dest: Path) -> None:
    data = rows(run / "cv/grid_summary.csv")
    if len(data) != 27 or any(r["model_selection_eligible"] != "True" for r in data):
        raise ValueError("heatmap eligibility caption requires 27/27 eligible")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=200, sharey=True)
    for axis, dim in zip(axes, (13, 26, 39)):
        group = {(int(r["states"]), int(r["mixtures"])): r for r in data if int(r["dimensions"]) == dim}
        matrix = np.array([[int(group[s, m]["n_correct"]) for m in (1, 2, 3)] for s in (3, 4, 5)])
        axis.imshow(matrix, cmap="Blues", vmin=105, vmax=140)
        for i in range(3):
            for j in range(3):
                axis.text(j, i, f"{matrix[i,j]}/140", ha="center", va="center",
                          color="white" if matrix[i,j] >= 124 else "black", fontsize=9)
        axis.set(title=f"D{dim}", xticks=range(3), xticklabels=(1, 2, 3),
                 yticks=range(3), yticklabels=(3, 4, 5), xlabel="Mixture / state")
    axes[0].set_ylabel("Số state")
    fig.suptitle("Grid BT3: số WAV OOF đúng trên 140; 27/27 cấu hình hợp lệ", fontsize=12)
    fig.tight_layout()
    fig.savefig(dest / "grid_heatmaps_eligible.png", dpi=200)
    plt.close(fig)


def draw_confusion(run: Path, dest: Path) -> None:
    metrics = json.loads((run / "test/test_metrics.json").read_text(encoding="utf-8"))
    data = rows(run / "test/confusion_matrix.csv")
    labels = "aeiou"
    matrix = np.array([[int(next(r for r in data if r["true_label"] == true)[f"pred_{pred}"])
                        for pred in labels] for true in labels])
    if matrix.sum() != 70 or np.trace(matrix) != 67:
        raise ValueError("test confusion totals differ from locked result")
    fig, axis = plt.subplots(figsize=(6, 5), dpi=200)
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=14)
    ties = {(r["true"], r["predicted"]) for r in metrics["largest_directed_confusions"]}
    for i, true in enumerate(labels):
        for j, pred in enumerate(labels):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                      color="white" if matrix[i, j] > 7 else "black")
            if (true, pred) in ties:
                axis.add_patch(plt.Rectangle((j - .48, i - .48), .96, .96,
                                             fill=False, edgecolor="#cf302c", lw=2.3))
    axis.set(xticks=range(5), yticks=range(5), xticklabels=list(labels), yticklabels=list(labels),
             xlabel="Dự đoán (cột)", ylabel="Nhãn thật (hàng)", title="Test: 67/70 đúng, 0 file lỗi xử lý")
    for label, tick in zip(labels, axis.get_yticklabels()):
        if label in metrics["most_errors_labels"]:
            tick.set_color("#c7501e")
        elif label in metrics["best_correct_labels"]:
            tick.set_color("#287a42")
    fig.text(.5, .015, "Cam: a/e/i cùng 1 lỗi; xanh: o/u cùng 14/14; viền đỏ: 3 cặp nhầm cùng 1 file.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(dest / "confusion_highlight_captioned.png", dpi=200)
    plt.close(fig)


def draw_final_em(run: Path, dest: Path) -> None:
    history = rows(run / "retrain/em_history.csv")
    diagnostics = {r["label"]: r for r in rows(run / "retrain/diagnostics.csv")}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=200)
    for label, axis in zip("aeiou", axes.flat):
        points = [r for r in history if r["label"] == label]
        if len(points) != int(diagnostics[label]["iterations"]):
            raise ValueError(f"missing EM history: {label}")
        axis.plot([int(r["iteration"]) for r in points],
                  [float(r["log_likelihood"]) for r in points], color="#246c9b")
        axis.set(title=f"/{label}/ · 28 WAV train · {len(points)} vòng",
                 xlabel="Vòng EM", ylabel="Raw train log likelihood")
    axes.flat[-1].axis("off")
    fig.suptitle("Năm model cuối D26/S5/M1; trục y riêng từng lớp, không so độ cao giữa lớp", fontsize=12)
    fig.tight_layout()
    fig.savefig(dest / "em_final_five_panel_captioned.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--source-run", default="final_20261208")
    parser.add_argument("--handoff-id", default="handoff_20261208")
    args = parser.parse_args()
    root = args.project_root.resolve()
    run = root / "results/bt3/stage05_06" / args.source_run
    out = root / "results/bt3/stage07_handoff" / args.handoff_id
    dest = out / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((out / "BASELINE_SHA256.json").read_text(encoding="utf-8"))
    verify_original_hashes(run, baseline)
    predictions = {r["sample_id"]: r for r in rows(run / "test/test_predictions.csv")}
    selection = rows(run / "test/viterbi_selection.csv")
    statuses = {r["sample_id"]: r for r in rows(run / "test/viterbi_status.csv")}
    paths = rows(run / "test/viterbi_paths.csv")
    provenance = {r["sample_id"]: r["source_sha256"] for r in rows(run / "test/test_feature_provenance.csv")}
    feature_config = yaml.safe_load((run / "cv/stage02_config.yaml").read_text(encoding="utf-8"))
    if len(selection) != 5 or feature_config["algorithm_version"] != "bt3-stage02-v2":
        raise ValueError("Viterbi selection/config invalid")
    checks = []
    for item in selection:
        sid = item["sample_id"]
        checks.append(draw_viterbi(root, run, dest, predictions[sid],
                                   [r for r in paths if r["sample_id"] == sid],
                                   statuses[sid], feature_config, provenance[sid]))
    draw_tradeoff(run, dest)
    draw_heatmaps(run, dest)
    draw_confusion(run, dest)
    draw_final_em(run, dest)
    verify_original_hashes(run, baseline)
    output = {"source_run": baseline["source_run"], "result": "passed",
              "max_x_pixel_deviation_all_figures": max(r["max_x_pixel_deviation"] for r in checks),
              "viterbi_checks": checks,
              "figure_sha256": {p.name: sha(p) for p in sorted(dest.glob("*.png"))}}
    (out / "FIGURE_CHECKS.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"result": output["result"], "viterbi_figures": len(checks),
                      "max_x_pixel_deviation": output["max_x_pixel_deviation_all_figures"],
                      "figures": len(output["figure_sha256"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()

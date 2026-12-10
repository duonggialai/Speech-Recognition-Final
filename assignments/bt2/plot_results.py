"""Render slide-style charts from saved BT2 runs without retraining."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.colors import ListedColormap


LABELS = ("a", "e", "i", "o", "u")
RUNS = Path(__file__).resolve().parent / "results"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def draw_correctness(axis: plt.Axes, predictions: list[dict[str, str]]) -> None:
    speakers = sorted({row["speaker_id"] for row in predictions})
    lookup = {(row["speaker_id"], row["true_label"]): row for row in predictions}
    if len(lookup) != len(speakers) * len(LABELS):
        raise ValueError("incomplete speaker-by-vowel prediction grid")
    grid = np.zeros((len(speakers), len(LABELS)), dtype=int)
    for i, speaker in enumerate(speakers):
        for j, label in enumerate(LABELS):
            row = lookup[speaker, label]
            is_correct = row["correct"].lower() == "true" and row["status"] == "ok"
            grid[i, j] = int(is_correct)
            if not is_correct:
                axis.text(j, i, row["predicted_label"] or "ERR", ha="center", va="center", fontsize=8, weight="bold")
    axis.imshow(grid, cmap=ListedColormap(["#f7b6b2", "#c7e9e4"]), vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(LABELS)), [f"/{label}/" for label in LABELS])
    axis.set_yticks(range(len(speakers)), speakers, fontsize=8)
    axis.set_xticks(np.arange(-.5, len(LABELS), 1), minor=True)
    axis.set_yticks(np.arange(-.5, len(speakers), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=1)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.set_title(f"Correct / incorrect by speaker ({int(grid.sum())}/{grid.size})\nRed cells show predicted label")


def draw_confusion(axis: plt.Axes, path: Path) -> None:
    rows = read_csv(path)
    matrix = np.asarray([[int(row[f"predicted_{label}"]) for label in LABELS] for row in rows])
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(14, int(matrix.max())))
    axis.set_xticks(range(5), [f"/{label}/" for label in LABELS])
    axis.set_yticks(range(5), [f"/{label}/" for label in LABELS])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title("Confusion matrix")
    for i in range(5):
        for j in range(5):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i, j] > 7 else "black")


def draw_prototypes(axis: plt.Axes, path: Path) -> None:
    rows = read_csv(path)
    for row in rows:
        axis.plot(range(13), [float(row[f"c{i}"]) for i in range(13)], marker="o", markersize=3, label=f"/{row['label']}/")
    axis.set_xticks(range(13))
    axis.set_xlabel("MFCC coefficient (C0–C12)")
    axis.set_ylabel("Mean coefficient value")
    axis.set_title("Five MFCC prototypes (K=1)")
    axis.grid(alpha=.2)
    axis.legend(ncol=5, fontsize=9)


def render_segmentation(row: dict[str, str], destination: Path) -> Path:
    audio_path = Path(__file__).resolve().parents[2] / row["path"]
    audio, sample_rate = sf.read(audio_path)
    if audio.ndim != 1:
        raise ValueError(f"expected mono waveform: {audio_path}")
    t = np.arange(len(audio)) / sample_rate
    speech_start, speech_end = int(row["speech_start"]) / sample_rate, int(row["speech_end"]) / sample_rate
    stable_start, stable_end = int(row["stable_start"]) / sample_rate, int(row["stable_end"]) / sample_rate
    fig, axis = plt.subplots(figsize=(12, 4), layout="constrained")
    axis.plot(t, audio, color="#315f86", linewidth=.55, label="Waveform")
    axis.axvspan(speech_start, speech_end, color="#b7dbed", alpha=.55, label="Detected vowel")
    axis.axvspan(stable_start, stable_end, color="#ffca84", alpha=.75, label="Stable middle third")
    for point in (speech_start, speech_end, stable_start, stable_end):
        axis.axvline(point, color="#ac3c3c", linestyle="--", linewidth=.8)
    axis.set(xlabel="Time (s)", ylabel="Amplitude", title=f"BT2 STE segmentation — {row['sample_id']}")
    axis.legend(ncol=3)
    destination.parent.mkdir(exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return destination


def render_baseline(run: Path) -> list[Path]:
    baseline = run / "baseline_k1"
    predictions = read_csv(baseline / "predictions.csv")
    figures = run / "slide_figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout="constrained")
    draw_prototypes(axes[0, 0], baseline / "prototypes.csv")
    draw_confusion(axes[0, 1], baseline / "confusion_matrix.csv")
    draw_correctness(axes[1, 0], predictions)
    axes[1, 1].axis("off")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    axes[1, 1].text(.05, .65, f"MFCC: 13 dimensions\nK: 1 prototype per vowel\nCorrect: {summary['n_correct']}/{summary['n_expected']}\nAccuracy: {100 * summary['accuracy']:.2f}%", transform=axes[1, 1].transAxes, fontsize=18, va="center")
    fig.suptitle(f"BT2 / {run.name} — saved test results", fontsize=17, weight="bold")
    path = figures / "slide_overview.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path, render_segmentation(predictions[0], figures / "segmentation_example.png")]


def render_advanced(run: Path) -> list[Path]:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    best_k = int(summary["best_k"])
    best = run / f"k_{best_k}"
    predictions = read_csv(best / "predictions.csv")
    figures = run / "slide_figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), layout="constrained")
    draw_prototypes(axes[0, 0], run / "baseline_k1" / "prototypes.csv")
    baseline = summary["baseline"]
    entries = [(1, float(baseline["accuracy"]))] + [(int(k), float(v)) for k, v in summary["accuracy_by_k"].items()]
    entries.sort()
    bars = axes[0, 1].bar([str(k) for k, _ in entries], [100 * score for _, score in entries], color=["#3a9c8c" if k == best_k else "#3488bd" for k, _ in entries])
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].set_xlabel("Clusters per vowel (K)")
    axes[0, 1].set_ylabel("Test accuracy (%)")
    axes[0, 1].set_title("MFCC baseline and K-means (70 test files)")
    axes[0, 1].bar_label(bars, fmt="%.2f%%", padding=3)
    draw_confusion(axes[1, 0], best / "confusion_matrix.csv")
    draw_correctness(axes[1, 1], predictions)
    fig.suptitle(f"BT2 / {run.name} — best observed K={best_k}", fontsize=17, weight="bold")
    path = figures / "slide_overview.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout="constrained")
    for k, axis in zip(range(1, 6), axes.flat):
        rows = read_csv(run / "baseline_k1" / "prototypes.csv") if k == 1 else read_csv(run / f"k_{k}" / "centroids.csv")
        selected = [row for row in rows if row["label"] == "a"]
        if len(selected) != k:
            raise ValueError(f"expected {k} saved /a/ vectors for K={k}")
        for index, row in enumerate(selected, 1):
            axis.plot(range(13), [float(row[f"c{i}"]) for i in range(13)], marker="o", markersize=2.5, label=f"C{index}")
        axis.set_title(f"/a/ — K={k}")
        axis.set_xticks(range(13))
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("BT2 /a/ reference vectors by K (saved training results)", fontsize=16)
    cluster_path = figures / "vowel_a_centroids_k1_to_k5.png"
    fig.savefig(cluster_path, dpi=150)
    plt.close(fig)
    return [path, cluster_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="render one saved run; default renders all BT2 runs")
    args = parser.parse_args()
    runs = [RUNS / args.run_id] if args.run_id else sorted(path for path in RUNS.iterdir() if path.is_dir())
    for run in runs:
        if not run.is_dir() or not (run / "summary.json").is_file():
            parser.error(f"run with summary.json not found: {run}")
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        paths = render_advanced(run) if summary.get("mode") == "advanced" else render_baseline(run)
        for path in paths:
            print(path)


if __name__ == "__main__":
    main()

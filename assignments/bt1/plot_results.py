"""Render slide-style charts from saved BT1 runs without retraining."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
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
    axis.set(xlabel="Time (s)", ylabel="Amplitude", title=f"BT1 STE segmentation — {row['sample_id']}")
    axis.legend(ncol=3)
    destination.parent.mkdir(exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return destination


def render_test_run(run: Path) -> list[Path]:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    n_fft = int(summary["best_n_fft"])
    selected = run / f"fft_{n_fft}"
    predictions = read_csv(selected / "predictions.csv")
    accuracy = read_csv(run / "accuracy_by_fft.csv")
    prototypes = read_csv(selected / "prototypes.csv")
    figures = run / "slide_figures"
    figures.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(17, 10), layout="constrained")
    axes[0, 0].set_title(f"Five FFT prototypes (N_FFT={n_fft}, 0-8 kHz)")
    x = np.arange(n_fft // 2 + 1) * 16_000 / n_fft
    for row in prototypes:
        values = np.asarray([float(row[f"bin_{i}"]) for i in range(n_fft // 2 + 1)])
        axes[0, 0].plot(x, values, label=f"/{row['label']}/", linewidth=1.5)
    axes[0, 0].set_xlabel("Frequency (Hz)")
    axes[0, 0].set_ylabel("Mean FFT magnitude (run scale)")
    axes[0, 0].legend(ncol=5, fontsize=9)
    axes[0, 0].grid(alpha=.2)

    bars = axes[0, 1].bar([str(row["n_fft"]) for row in accuracy], [100 * float(row["accuracy"]) for row in accuracy], color="#3488bd")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].set_title("Test accuracy by N_FFT (70 files)")
    axes[0, 1].set_xlabel("N_FFT")
    axes[0, 1].set_ylabel("Accuracy (%)")
    axes[0, 1].bar_label(bars, fmt="%.2f%%", padding=3)
    draw_confusion(axes[1, 0], selected / "confusion_matrix.csv")
    draw_correctness(axes[1, 1], predictions)
    fig.suptitle(f"BT1 / {run.name} — saved test results", fontsize=17, weight="bold")
    path = figures / "slide_overview.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 8), layout="constrained")
    draw_correctness(axis, predictions)
    path_grid = figures / "correctness_by_speaker.png"
    fig.savefig(path_grid, dpi=150)
    plt.close(fig)
    paths = [path, path_grid]
    if run.name == "baseline_v1":
        paths.append(render_segmentation(predictions[0], figures / "segmentation_example.png"))
    return paths


def render_validation_run(run: Path) -> list[Path]:
    rows = read_csv(run / "fold_results.csv")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["normalization"]].append(row)
    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    for name, values in sorted(groups.items()):
        values.sort(key=lambda row: int(row["fold"]))
        folds = [int(row["fold"]) for row in values]
        scores = [100 * float(row["accuracy"]) for row in values]
        axis.plot(folds, scores, marker="o", linewidth=2, label=f"{name}: mean {np.mean(scores):.2f}%")
    axis.set_xticks(sorted({int(row["fold"]) for row in rows}))
    axis.set_ylim(0, 105)
    axis.set_xlabel("Speaker-grouped train fold")
    axis.set_ylabel("Validation accuracy (%)")
    axis.set_title(f"BT1 / {run.name}\nTrain-only validation; no test files")
    axis.grid(alpha=.25)
    axis.legend()
    figures = run / "slide_figures"
    figures.mkdir(exist_ok=True)
    path = figures / "validation_by_fold.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


def render_comparisons(runs: list[Path]) -> list[Path]:
    test_runs = [run for run in runs if (run / "accuracy_by_fft.csv").is_file()]
    validation_runs = [run for run in runs if (run / "fold_results.csv").is_file()]
    outputs: list[Path] = []
    if test_runs:
        fig, axis = plt.subplots(figsize=(11, 5), layout="constrained")
        values = sorted({int(row["n_fft"]) for run in test_runs for row in read_csv(run / "accuracy_by_fft.csv")})
        width = .8 / len(test_runs)
        for index, run in enumerate(test_runs):
            scores = {int(row["n_fft"]): 100 * float(row["accuracy"]) for row in read_csv(run / "accuracy_by_fft.csv")}
            axis.bar(np.arange(len(values)) - .4 + (index + .5) * width, [scores.get(n_fft, np.nan) for n_fft in values], width=width, label=run.name)
        axis.set_xticks(range(len(values)), [str(value) for value in values])
        axis.set_ylim(0, 105)
        axis.set(xlabel="N_FFT", ylabel="Test accuracy (%)", title="BT1 — comparison of saved test versions (70 files)")
        axis.legend(fontsize=9)
        axis.grid(axis="y", alpha=.2)
        path = RUNS / "version_comparison.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(path)
    if validation_runs:
        fig, axis = plt.subplots(figsize=(11, 6), layout="constrained")
        for run in validation_runs:
            grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for row in read_csv(run / "fold_results.csv"):
                grouped[row["normalization"]].append((int(row["fold"]), 100 * float(row["accuracy"])))
            for normalization, values in grouped.items():
                values.sort()
                scores = [score for _, score in values]
                label = f"{run.name} / {normalization} ({np.mean(scores):.2f}%)"
                axis.plot([fold for fold, _ in values], scores, marker="o", linewidth=1.5, label=label)
        axis.set_xticks(range(1, 6))
        axis.set_ylim(0, 105)
        axis.set(xlabel="Speaker-grouped train fold", ylabel="Validation accuracy (%)", title="BT1 — comparison of train-only validation versions")
        axis.legend(fontsize=8, loc="lower left")
        axis.grid(alpha=.2)
        path = RUNS / "validation_comparison.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="render one saved run; default renders all BT1 runs")
    args = parser.parse_args()
    runs = [RUNS / args.run_id] if args.run_id else sorted(path for path in RUNS.iterdir() if path.is_dir())
    for run in runs:
        if not run.is_dir() or not (run / "summary.json").is_file():
            parser.error(f"run with summary.json not found: {run}")
        paths = render_validation_run(run) if run.name.startswith("validation_") else render_test_run(run)
        for path in paths:
            print(path)
    if not args.run_id:
        for path in render_comparisons(runs):
            print(path)


if __name__ == "__main__":
    main()

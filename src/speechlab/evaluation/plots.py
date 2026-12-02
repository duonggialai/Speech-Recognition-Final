"""Plot helpers with non-interactive, file-oriented output."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: Sequence[str],
    output_path: str | Path,
    *,
    title: str = "Confusion matrix",
) -> Path:
    values = np.asarray(matrix)
    if values.shape != (len(labels), len(labels)):
        raise ValueError("confusion matrix shape does not match labels")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        values,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=axis,
    )
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def plot_waveform_regions(
    waveform: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    *,
    speech: tuple[int, int] | None = None,
    stable: tuple[int, int] | None = None,
    title: str = "Waveform and detected regions",
) -> Path:
    signal = np.asarray(waveform)
    times = np.arange(signal.size) / sample_rate
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 3.5))
    axis.plot(times, signal, linewidth=0.8, color="black")
    if speech:
        axis.axvspan(speech[0] / sample_rate, speech[1] / sample_rate, alpha=0.2)
    if stable:
        axis.axvspan(
            stable[0] / sample_rate,
            stable[1] / sample_rate,
            alpha=0.25,
            color="tab:green",
        )
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Amplitude")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output

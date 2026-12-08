"""Publication-size figures for raw vowel dataset exploration."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from .analysis import LABELS, read_pcm


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def distribution_plots(metadata: list[dict], audio: list[dict], out: Path) -> None:
    """Plot dataset counts and unprocessed duration/RMS distributions."""
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    for name, counts, xlabel in (
        ("speaker_counts", Counter(r["split"] for r in metadata), "Split"),
        ("vowel_counts", Counter((r["split"], r["vowel_label"]) for r in metadata), "Vowel"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        if name == "speaker_counts":
            values = [len({r["speaker_id"] for r in metadata if r["split"] == s}) for s in ("train", "test")]
            ax.bar(["train", "test"], values, color=["#2868a0", "#dd8742"])
        else:
            x = np.arange(5)
            ax.bar(x - .2, [counts["train", l] for l in LABELS], .4, label="train", color="#2868a0")
            ax.bar(x + .2, [counts["test", l] for l in LABELS], .4, label="test", color="#dd8742")
            ax.set_xticks(x, LABELS)
            ax.legend()
        ax.set(xlabel=xlabel, ylabel="Files" if name == "vowel_counts" else "Speakers", title=name.replace("_", " ").title())
        _save(fig, out / f"{name}.png")
    speakers = sorted({r["speaker_id"] for r in metadata})
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(speakers, [sum(r["speaker_id"] == s for r in metadata) for s in speakers], color="#2868a0")
    ax.tick_params(axis="x", rotation=90)
    ax.set(xlabel="Speaker ID", ylabel="Files", title="Files per speaker")
    _save(fig, out / "files_per_speaker.png")
    for key, rows, unit in (("duration", metadata, "seconds"), ("rms", audio, "normalized amplitude")):
        field = "duration_seconds" if key == "duration" else "rms"
        valid = [r for r in rows if r[field] != ""]
        fig, ax = plt.subplots(figsize=(7, 4))
        for split, color in (("train", "#2868a0"), ("test", "#dd8742")):
            ax.hist([r[field] for r in valid if r["split"] == split], bins=18, alpha=.55, label=split, color=color)
        ax.set(xlabel=f"{key.upper()} ({unit})", ylabel="Files", title=f"{key.upper()} distribution")
        ax.legend()
        _save(fig, out / f"{key}_histogram.png")
        fig, ax = plt.subplots(figsize=(8, 4))
        data = [[r[field] for r in valid if r["vowel_label"] == label] for label in LABELS]
        ax.boxplot(data, tick_labels=LABELS)
        ax.set(xlabel="Vowel", ylabel=f"{key.upper()} ({unit})", title=f"{key.upper()} by vowel")
        _save(fig, out / f"{key}_by_vowel.png")


def _wave(ax, root: Path, row: dict) -> None:
    samples, rate, _, _ = read_pcm(root / row["file_path"])
    ax.plot(np.arange(len(samples)) / rate, samples[:, 0], lw=.55, color="#2868a0")
    ax.set_ylim(-1, 1)
    ax.set(ylabel="Amplitude", xlabel="Time (s)", title=f'{row["speaker_id"]} /{row["vowel_label"]}/ {row["file_name"]}')


def waveform_plots(root: Path, metadata: list[dict], issues: list[dict], out: Path, seed: int) -> None:
    """Choose reproducible train examples and use a shared amplitude scale."""
    rng = np.random.default_rng(seed)
    train = [r for r in metadata if r["split"] == "train" and r["is_valid"]]
    complete = sorted(s for s in {r["speaker_id"] for r in train} if {r["vowel_label"] for r in train if r["speaker_id"] == s} == set(LABELS))
    if complete:
        speaker = str(rng.choice(complete))
        selected = [next(r for r in train if r["speaker_id"] == speaker and r["vowel_label"] == l) for l in LABELS]
        fig, axes = plt.subplots(5, 1, figsize=(10, 11))
        for ax, row in zip(axes, selected):
            _wave(ax, root, row)
        fig.suptitle(f"Five vowels, speaker {speaker}")
        _save(fig, out / "waveforms_one_speaker.png")
    for label in LABELS:
        rows = sorted((r for r in train if r["vowel_label"] == label), key=lambda r: r["speaker_id"])
        speakers = sorted({r["speaker_id"] for r in rows})
        if len(speakers) < 5:
            continue
        chosen = rng.choice(speakers, size=5, replace=False)
        fig, axes = plt.subplots(5, 1, figsize=(10, 11))
        for ax, speaker in zip(axes, chosen):
            _wave(ax, root, next(r for r in rows if r["speaker_id"] == speaker))
        fig.suptitle(f"Vowel /{label}/, five train speakers")
        _save(fig, out / f"waveforms_{label}_five_speakers.png")
    flagged = {r["file_path"] for r in issues if r["issue"] in {"near_silence", "near_clipping", "dc_offset", "duration_seconds_outlier", "rms_outlier"}}
    unusual = [r for r in train if r["file_path"] in flagged][:3]
    if unusual:
        fig, axes = plt.subplots(len(unusual), 1, figsize=(10, 3 * len(unusual)), squeeze=False)
        for ax, row in zip(axes[:, 0], unusual):
            _wave(ax, root, row)
        _save(fig, out / "waveforms_flagged.png")
    # One example per vowel for short-time observations. This is exploratory only.
    for label in LABELS:
        rows = [r for r in train if r["vowel_label"] == label]
        if not rows:
            continue
        row = rows[0]
        samples, rate, _, _ = read_pcm(root / row["file_path"])
        signal = samples[:, 0]
        frame, hop = round(rate * .025), round(rate * .010)
        windows = np.lib.stride_tricks.sliding_window_view(signal, frame)[::hop] if len(signal) >= frame else np.empty((0, frame))
        t = (np.arange(len(windows)) * hop + frame / 2) / rate
        rms = np.sqrt(np.mean(windows**2, axis=1)) if len(windows) else []
        zcr = np.mean(np.signbit(windows[:, 1:]) != np.signbit(windows[:, :-1]), axis=1) if len(windows) else []
        f, ts, s = spectrogram(signal, rate, nperseg=frame, noverlap=frame-hop, nfft=512)
        fig, axes = plt.subplots(4, 1, figsize=(10, 10))
        axes[0].plot(np.arange(len(signal)) / rate, signal, lw=.55)
        axes[0].set(ylabel="Amplitude", title=f'{row["speaker_id"]} /{label}/ {row["file_name"]} — raw signal')
        axes[1].plot(t, rms); axes[1].set(ylabel="RMS")
        axes[2].plot(t, zcr); axes[2].set(ylabel="ZCR")
        axes[3].pcolormesh(ts, f, 10*np.log10(np.maximum(s, 1e-12)), shading="auto")
        axes[3].set(xlabel="Time (s)", ylabel="Frequency (Hz)", title="Spectrogram (dB)")
        for ax in axes[:3]: ax.set_xlabel("Time (s)")
        _save(fig, out / f"time_structure_{label}.png")

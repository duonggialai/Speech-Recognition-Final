"""Train-only diagnostic figures for endpoint and MFCC sequences."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from assignments.bt3.stage01.analysis import read_pcm


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def endpoint_plot(path: Path, ep: dict, cfg: dict, dest: Path, title: str) -> None:
    x, sr, _, _ = read_pcm(path)
    t = np.arange(len(x))/sr
    rt = (np.arange(len(ep["rms_trace"]))*cfg["hop_samples"]+cfg["frame_samples"]/2)/sr
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(t, x[:, 0], lw=.5)
    axes[0].axvspan(ep["full_start"]/sr, ep["full_end"]/sr, color="tab:blue", alpha=.15, label="full_speech incl. padding")
    axes[0].axvspan(ep["stable_start"]/sr, ep["stable_end"]/sr, color="tab:orange", alpha=.3, label="stable_third")
    for k in ("raw_start", "raw_end"):
        axes[0].axvline(ep[k]/sr, color="black", ls="--", lw=.8)
    axes[0].set(ylabel="Amplitude", title=title)
    axes[0].legend(loc="upper right")
    axes[1].plot(rt, ep["rms_trace"], label="smoothed RMS")
    axes[1].axhline(ep["threshold_rms"], color="tab:red", ls="--", label="threshold")
    axes[1].set(xlabel="Time in source WAV (s)", ylabel="RMS amplitude")
    axes[1].legend()
    save(fig, dest)


def overview(rows: list[dict], dest: Path) -> None:
    good = [r for r in rows if r["status"] == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist([float(r["speech_raw_ratio"]) for r in good], bins=20, color="steelblue")
    axes[0].set(xlabel="Unpadded speech / raw duration", ylabel="Train WAV count")
    axes[1].scatter([int(r["full_frames"]) for r in good], [int(r["stable_frames"]) for r in good], s=16)
    axes[1].set(xlabel="full_speech frames", ylabel="stable_third frames")
    save(fig, dest)


def feature_panels(feature: dict, dest: Path, title: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    for ax, key, label in zip(axes, ("static", "delta", "delta2"), ("C0–C12", "Delta", "Delta-delta")):
        data = feature[key].T
        bound = max(float(np.max(np.abs(data))), 1e-9)
        im = ax.imshow(data, aspect="auto", origin="lower", extent=[feature["times"][0], feature["times"][-1], 0, 13], cmap="coolwarm", vmin=-bound, vmax=bound)
        ax.set(ylabel=f"{label} index", title=label)
        fig.colorbar(im, ax=ax, label="Value")
    axes[-1].set_xlabel("Frame center in source WAV (s)")
    fig.suptitle(title)
    fig.savefig(dest, dpi=220, bbox_inches="tight")
    plt.close(fig)


def scatter(points: dict[str, np.ndarray], dest: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for label in "aeiou":
        p = points.get(label)
        if p is not None and len(p):
            ax.scatter(p[:, 1], p[:, 2], s=9, alpha=.5, label=f"/{label}/")
    ax.set(xlabel="MFCC C1", ylabel="MFCC C2", title="Train MFCC frames: 8 seeded frames per WAV")
    ax.legend()
    save(fig, dest)

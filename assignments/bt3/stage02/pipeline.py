"""Explicit 400-sample MFCC and train-only endpoint extraction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct, rfft

from assignments.bt3.stage01.analysis import read_pcm


def frames(signal: np.ndarray, length: int, hop: int) -> np.ndarray:
    """Return complete uncentered frames with no tail padding."""
    if len(signal) < length:
        raise ValueError(f"signal shorter than {length}-sample frame")
    return np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(signal, length)[::hop])


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    changes = np.diff(np.pad(mask.astype(int), (1, 1)))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def endpoint(signal: np.ndarray, cfg: dict) -> dict:
    """Find the longest sustained RMS region and retain unpadded boundaries."""
    length, hop, opt = cfg["frame_samples"], cfg["hop_samples"], cfg["endpoint"]
    x = frames(signal, length, hop)
    rms = np.sqrt(np.mean(x.astype(np.float64)**2, axis=1))
    smooth = np.convolve(rms, np.ones(opt["smooth_frames"]) / opt["smooth_frames"], mode="same")
    edge_n = max(1, int(len(smooth) * opt["edge_fraction"]))
    noise = float(np.median(np.r_[smooth[:edge_n], smooth[-edge_n:]]))
    reference = float(np.quantile(smooth, opt["peak_quantile"]))
    if reference <= 1e-6:
        raise ValueError("no sustained speech region: negligible energy")
    low = float(np.quantile(smooth, 0.10))
    if reference / max(low, 1e-6) < opt["min_contrast_p90_p10"]:
        raise ValueError("insufficient energy contrast for speech endpoint")
    # Edge windows can contain the vowel; cap their influence by a robust
    # upper energy quantile rather than assuming the edges are pure noise.
    threshold = max(min(noise * opt["noise_multiplier"], reference * opt["noise_cap_fraction"]), reference * opt["relative_floor"], 1e-6)
    mask = smooth >= threshold
    positions = np.flatnonzero(mask)
    for a, b in zip(positions[:-1], positions[1:]):
        if 0 < b-a-1 <= opt["max_gap_frames"]:
            mask[a+1:b] = True
    candidates = [r for r in _runs(mask) if r[1]-r[0] >= opt["min_speech_frames"]]
    if not candidates:
        raise ValueError("no sustained speech region")
    first, last = max(candidates, key=lambda r: r[1]-r[0])
    raw_start, raw_end = int(first*hop), int(min(len(signal), (last-1)*hop+length))
    pad = opt["padding_samples"]
    return {"raw_start": raw_start, "raw_end": raw_end,
            "full_start": max(0, raw_start-pad), "full_end": min(len(signal), raw_end+pad),
            "stable_start": raw_start+(raw_end-raw_start)//3,
            "stable_end": raw_start+2*(raw_end-raw_start)//3,
            "noise_rms": noise, "reference_rms": reference, "threshold_rms": threshold,
            "rms_trace": smooth, "mask": mask}


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0*np.log10(1.0+hz/700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0*(10.0**(mel/2595.0)-1.0)


def mel_bank(cfg: dict) -> np.ndarray:
    """Unnormalized HTK triangular filters on the rFFT frequency grid."""
    freqs = np.linspace(0, cfg["sample_rate"]/2, cfg["n_fft"]//2+1)
    points = _mel_to_hz(np.linspace(_hz_to_mel(cfg["fmin"]), _hz_to_mel(cfg["fmax"]), cfg["n_mels"]+2))
    bank = np.zeros((cfg["n_mels"], len(freqs)))
    for i in range(cfg["n_mels"]):
        left, mid, right = points[i:i+3]
        bank[i] = np.maximum(0, np.minimum((freqs-left)/(mid-left), (right-freqs)/(right-mid)))
    return bank


def deltas(static: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Five-frame regression with edge replication; second order on first delta."""
    def one(x: np.ndarray) -> np.ndarray:
        padded = np.pad(x, ((2, 2), (0, 0)), mode="edge")
        return (2*(padded[4:]-padded[:-4]) + padded[3:-1]-padded[1:-3])/10.0
    first = one(static)
    return first, one(first)


def features(signal: np.ndarray, offset: int, cfg: dict, bank: np.ndarray) -> dict:
    """Crop waveform first, then calculate static and derivatives within that region."""
    x = frames(signal, cfg["frame_samples"], cfg["hop_samples"])
    windowed = x*np.hamming(cfg["frame_samples"])
    power = np.abs(rfft(windowed, n=cfg["n_fft"], axis=1))**2
    mel = power @ bank.T
    static = dct(np.log(np.maximum(mel, cfg["log_floor"])), type=2, norm="ortho", axis=1)[:, :13]
    first, second = deltas(static)
    times = (offset + np.arange(len(x))*cfg["hop_samples"] + cfg["frame_samples"]/2)/cfg["sample_rate"]
    return {"static": static.astype(np.float32), "delta": first.astype(np.float32),
            "delta2": second.astype(np.float32), "times": times,
            "D13": static.astype(np.float32), "D26": np.column_stack((static, first)).astype(np.float32),
            "D39": np.column_stack((static, first, second)).astype(np.float32)}


def cache_key(sha256: str, region: str, cfg: dict) -> str:
    """Bind a feature artifact to source bytes, region, and full effective config."""
    payload = json.dumps({"sha256": sha256, "region": region, "config": cfg}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def process(path: Path, sha256: str, cfg: dict, bank: np.ndarray) -> tuple[dict, dict]:
    """Load mono PCM without resampling and build both time-sequence candidates."""
    samples, sr, width, fmt = read_pcm(path)
    if sr != cfg["sample_rate"] or samples.shape[1] != 1 or not np.isfinite(samples).all():
        raise ValueError(f"expected finite mono {cfg['sample_rate']} Hz PCM, got {sr} Hz/{samples.shape[1]} channels")
    signal = samples[:, 0]
    ep = endpoint(signal, cfg)
    variants = {}
    for region, prefix in (("full_speech", "full"), ("stable_third", "stable")):
        start, end = ep[f"{prefix}_start"], ep[f"{prefix}_end"]
        variants[region] = features(signal[start:end], start, cfg, bank)
    return ep, variants

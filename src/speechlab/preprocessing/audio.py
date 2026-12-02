"""Validated audio loading and deterministic resampling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


class AudioLoadError(ValueError):
    """Raised when an audio sample violates the loader contract."""


@dataclass(frozen=True)
class AudioSample:
    path: Path
    waveform: np.ndarray
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    duration_sec: float
    peak: float


def _resample(waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    divisor = math.gcd(source_rate, target_rate)
    up = target_rate // divisor
    down = source_rate // divisor
    return resample_poly(waveform, up, down).astype(np.float32, copy=False)


def load_audio(
    path: str | Path,
    *,
    target_sample_rate: int | None = None,
    mono_policy: str = "downmix_if_needed",
) -> AudioSample:
    audio_path = Path(path).resolve()
    if not audio_path.is_file():
        raise AudioLoadError(f"audio file does not exist: {audio_path}")

    try:
        waveform_2d, sample_rate = sf.read(
            audio_path, dtype="float32", always_2d=True
        )
    except (OSError, RuntimeError, sf.LibsndfileError) as exc:
        raise AudioLoadError(f"cannot read {audio_path}: {exc}") from exc

    if waveform_2d.shape[0] == 0:
        raise AudioLoadError(f"empty audio file: {audio_path}")
    if not np.isfinite(waveform_2d).all():
        raise AudioLoadError(f"audio contains NaN or Inf: {audio_path}")

    original_channels = int(waveform_2d.shape[1])
    if original_channels == 1:
        waveform = waveform_2d[:, 0]
    elif mono_policy == "downmix_if_needed":
        waveform = waveform_2d.mean(axis=1, dtype=np.float32)
    elif mono_policy == "reject":
        raise AudioLoadError(
            f"expected mono audio, found {original_channels} channels: {audio_path}"
        )
    else:
        raise AudioLoadError(f"unsupported mono policy: {mono_policy}")

    original_rate = int(sample_rate)
    output_rate = original_rate
    if target_sample_rate is not None:
        if target_sample_rate <= 0:
            raise AudioLoadError("target_sample_rate must be positive")
        if target_sample_rate != original_rate:
            waveform = _resample(waveform, original_rate, target_sample_rate)
            output_rate = int(target_sample_rate)

    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    peak = float(np.max(np.abs(waveform), initial=0.0))
    return AudioSample(
        path=audio_path,
        waveform=waveform,
        sample_rate=output_rate,
        original_sample_rate=original_rate,
        original_channels=original_channels,
        duration_sec=len(waveform) / output_rate,
        peak=peak,
    )

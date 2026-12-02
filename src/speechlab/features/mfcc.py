"""Explicit MFCC extraction for the shared pipeline."""

from __future__ import annotations

import numpy as np
import librosa

from speechlab.preprocessing.framing import samples_from_ms


def extract_mfcc(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    n_mfcc: int = 13,
    n_fft: int = 512,
    frame_length_ms: float = 25.0,
    hop_length_ms: float = 10.0,
    window: str = "hamming",
    center: bool = False,
    n_mels: int = 40,
    fmin: float = 0.0,
    fmax: float | None = None,
    include_c0: bool = True,
    replace_c0_with_log_energy: bool = False,
) -> np.ndarray:
    signal = np.asarray(waveform, dtype=np.float32)
    if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError("waveform must be finite, non-empty, and mono")
    if n_mfcc <= 0 or n_mels < n_mfcc:
        raise ValueError("n_mels must be greater than or equal to n_mfcc")

    win_length = samples_from_ms(frame_length_ms, sample_rate)
    hop_length = samples_from_ms(hop_length_ms, sample_rate)
    if n_fft < win_length:
        raise ValueError(f"n_fft={n_fft} must be >= win_length={win_length}")
    if not center and signal.size < n_fft:
        raise ValueError(
            f"waveform has {signal.size} samples, shorter than n_fft={n_fft}"
        )

    coefficient_count = n_mfcc if include_c0 else n_mfcc + 1
    coefficients = librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=coefficient_count,
        dct_type=2,
        norm="ortho",
        lifter=0,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode="constant",
        power=2.0,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        htk=False,
    )
    if not include_c0:
        coefficients = coefficients[1 : n_mfcc + 1]
    elif replace_c0_with_log_energy:
        rms = librosa.feature.rms(
            y=signal,
            frame_length=n_fft,
            hop_length=hop_length,
            center=center,
            pad_mode="constant",
        )[0]
        if rms.shape[0] != coefficients.shape[1]:
            raise RuntimeError("MFCC and frame-energy time axes do not match")
        coefficients[0] = np.log(np.maximum(rms**2, np.finfo(np.float32).eps))

    return np.ascontiguousarray(coefficients.T, dtype=np.float32)

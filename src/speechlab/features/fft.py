"""Full-length magnitude FFT features required by BT1."""

from __future__ import annotations

import numpy as np


def extract_fft(frames: np.ndarray, n_fft: int) -> np.ndarray:
    matrix = np.asarray(frames, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(f"expected non-empty 2-D frames, got {matrix.shape}")
    if n_fft < matrix.shape[1]:
        raise ValueError(
            f"n_fft={n_fft} is shorter than frame length={matrix.shape[1]}"
        )
    spectrum = np.fft.fft(matrix, n=n_fft, axis=1)
    return np.ascontiguousarray(np.abs(spectrum), dtype=np.float32)

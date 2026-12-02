"""First- and second-order temporal MFCC derivatives."""

from __future__ import annotations

import librosa
import numpy as np


def _delta(features: np.ndarray, order: int) -> np.ndarray:
    frame_count = features.shape[0]
    if frame_count < 3:
        return np.zeros_like(features)
    width = min(9, frame_count if frame_count % 2 == 1 else frame_count - 1)
    width = max(3, width)
    values = librosa.feature.delta(
        features.T,
        width=width,
        order=order,
        axis=-1,
        mode="nearest",
    )
    return np.ascontiguousarray(values.T, dtype=np.float32)


def add_deltas(static: np.ndarray, output_dimensions: int) -> np.ndarray:
    features = np.asarray(static, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 13:
        raise ValueError(f"expected static MFCC shape (T, 13), got {features.shape}")
    if output_dimensions == 13:
        return np.ascontiguousarray(features)
    first = _delta(features, order=1)
    if output_dimensions == 26:
        return np.ascontiguousarray(np.concatenate((features, first), axis=1))
    if output_dimensions == 39:
        second = _delta(features, order=2)
        return np.ascontiguousarray(
            np.concatenate((features, first, second), axis=1)
        )
    raise ValueError("output_dimensions must be one of 13, 26, or 39")

"""Distance primitives shared by BT1 and BT2."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def euclidean_distances(vector: np.ndarray, references: np.ndarray) -> np.ndarray:
    query = np.asarray(vector, dtype=np.float64)
    matrix = np.asarray(references, dtype=np.float64)
    if query.ndim != 1 or matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
        raise ValueError(
            f"incompatible shapes: vector={query.shape}, references={matrix.shape}"
        )
    return np.linalg.norm(matrix - query[None, :], axis=1)


def nearest_reference(
    vector: np.ndarray,
    references: np.ndarray,
    labels: Sequence[str],
) -> tuple[str, np.ndarray]:
    if len(labels) != len(references):
        raise ValueError("labels and references must have equal length")
    distances = euclidean_distances(vector, references)
    return labels[int(np.argmin(distances))], distances

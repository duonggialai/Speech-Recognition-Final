from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from assignments.bt2.pipeline import (
    LABELS,
    extract_file_mfcc,
    fit_mean_prototypes,
    mean_mfcc_frames,
    predict_mean_vector,
)
from speechlab.config import load_config
from speechlab.data.manifest import load_vowel_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_mean_mfcc_frames_returns_13_dimensions() -> None:
    frames = np.stack(
        [np.arange(13, dtype=np.float32), np.arange(13, dtype=np.float32) + 2]
    )
    vector = mean_mfcc_frames(frames)
    np.testing.assert_allclose(vector, np.arange(13) + 1)
    assert vector.shape == (13,)
    assert vector.dtype == np.float32


def test_mean_mfcc_frames_rejects_wrong_dimension() -> None:
    with pytest.raises(ValueError, match="M, 13"):
        mean_mfcc_frames(np.ones((3, 12), dtype=np.float32))


def test_fit_mean_prototypes_uses_equal_weight_file_vectors() -> None:
    vectors = {
        label: [
            np.zeros(13, dtype=np.float32),
            np.full(13, 10.0, dtype=np.float32),
        ]
        for label in LABELS
    }
    prototypes = fit_mean_prototypes(vectors, expected_per_label=2)
    assert prototypes.shape == (5, 13)
    np.testing.assert_allclose(prototypes, np.full((5, 13), 5.0))


def test_fit_mean_prototypes_requires_official_count() -> None:
    vectors = {label: [np.zeros(13, dtype=np.float32)] for label in LABELS}
    with pytest.raises(ValueError, match="expected 28"):
        fit_mean_prototypes(vectors, expected_per_label=28)


def test_predict_mean_vector_uses_smallest_euclidean_distance() -> None:
    prototypes = np.stack(
        [np.full(13, value, dtype=np.float32) for value in range(5)]
    )
    predicted, distances = predict_mean_vector(
        np.full(13, 2.1, dtype=np.float32), prototypes
    )
    assert predicted == "i"
    assert distances.shape == (5,)
    assert int(np.argmin(distances)) == 2


def test_one_real_train_file_produces_finite_mfcc() -> None:
    config = deepcopy(
        load_config(PROJECT_ROOT / "assignments/bt2/config.yaml", project_root=PROJECT_ROOT)
    )
    rows = load_vowel_manifest(PROJECT_ROOT, compute_hash=False)
    row = next(row for row in rows if row.split == "train" and row.label == "a")
    feature = extract_file_mfcc(PROJECT_ROOT, row, config)
    assert feature.frames.ndim == 2
    assert feature.frames.shape[1] == 13
    assert feature.mean_vector.shape == (13,)
    assert feature.frame_count > 0
    assert np.isfinite(feature.frames).all()

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from assignments.bt2.pipeline import (
    KMeansModel,
    LABELS,
    confusion_highlights,
    extract_file_mfcc,
    fit_kmeans_per_label,
    fit_mean_prototypes,
    mean_mfcc_frames,
    predict_kmeans_vector,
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


def test_fit_kmeans_per_label_uses_all_frames_and_is_deterministic() -> None:
    frames_by_label = {}
    for label_index, label in enumerate(LABELS):
        low = np.full((6, 13), label_index * 20.0, dtype=np.float32)
        high = np.full((6, 13), label_index * 20.0 + 5.0, dtype=np.float32)
        frames_by_label[label] = np.concatenate((low, high), axis=0)
    first = fit_kmeans_per_label(frames_by_label, 2, seed=7, n_init=5)
    second = fit_kmeans_per_label(frames_by_label, 2, seed=7, n_init=5)
    assert first.centroids.shape == (5, 2, 13)
    assert first.cluster_sizes.shape == (5, 2)
    np.testing.assert_array_equal(first.cluster_sizes.sum(axis=1), np.full(5, 12))
    np.testing.assert_allclose(first.centroids, second.centroids)


def test_predict_kmeans_vector_checks_all_five_times_k_centroids() -> None:
    centroids = np.full((5, 2, 13), 100.0, dtype=np.float32)
    centroids[2, 1] = 2.0
    model = KMeansModel(
        k=2,
        centroids=centroids,
        cluster_sizes=np.ones((5, 2), dtype=np.int64),
        inertia_by_label=(0.0,) * 5,
        iterations_by_label=(1,) * 5,
    )
    predicted, centroid, minimum_by_label, all_distances = predict_kmeans_vector(
        np.full(13, 2.1, dtype=np.float32), model
    )
    assert predicted == "i"
    assert centroid == 2
    assert minimum_by_label.shape == (5,)
    assert all_distances.shape == (5, 2)
    assert np.unravel_index(np.argmin(all_distances), all_distances.shape) == (2, 1)


def test_confusion_highlights_reports_best_diagonal_and_largest_error() -> None:
    matrix = np.array(
        [
            [13, 0, 0, 1, 0],
            [0, 12, 1, 1, 0],
            [0, 1, 11, 0, 2],
            [5, 1, 0, 8, 0],
            [0, 0, 0, 2, 12],
        ]
    )
    highlights = confusion_highlights(matrix)
    assert highlights["most_correct"] == {"label": "a", "count": 13, "cell": [0, 0]}
    assert highlights["most_misrecognized"] == {
        "label": "o",
        "total_errors": 6,
        "row": 3,
    }
    assert highlights["largest_confusion_pair"] == {
        "true_label": "o",
        "predicted_label": "a",
        "count": 5,
        "cell": [3, 0],
    }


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

from pathlib import Path

import numpy as np
import pytest

from assignments.bt1.pipeline import (
    LABELS,
    extract_file_vector,
    fit_prototypes,
    l2_normalize,
    mean_frame_spectra,
    pre_emphasize,
    predict_vector,
    smooth_frequency_bins,
    transform_magnitude,
)
from speechlab.data.manifest import load_vowel_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def test_mean_frame_spectra_is_first_equal_weight_average() -> None:
    spectra = np.array([[1.0, 3.0], [5.0, 7.0]], dtype=np.float32)
    vector = mean_frame_spectra(spectra)
    np.testing.assert_allclose(vector, [3.0, 5.0])
    assert vector.dtype == np.float32


def test_mean_frame_spectra_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="NaN or Inf"):
        mean_frame_spectra(np.array([[1.0, np.nan]], dtype=np.float32))


def test_transform_magnitude_linear_preserves_values() -> None:
    spectra = np.array([[0.0, 1.0, 3.0]], dtype=np.float32)
    np.testing.assert_array_equal(transform_magnitude(spectra, "linear"), spectra)


def test_transform_magnitude_log1p_matches_numpy() -> None:
    spectra = np.array([[0.0, 1.0, 3.0]], dtype=np.float32)
    transformed = transform_magnitude(spectra, "log1p")
    np.testing.assert_allclose(transformed, np.log1p(spectra), rtol=1e-6)
    assert transformed.dtype == np.float32


def test_transform_magnitude_rejects_negative_or_unknown_input() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        transform_magnitude(np.array([[-1.0]], dtype=np.float32), "log1p")
    with pytest.raises(ValueError, match="unsupported"):
        transform_magnitude(np.ones((1, 2), dtype=np.float32), "sqrt")


def test_pre_emphasize_applies_first_order_filter() -> None:
    waveform = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    np.testing.assert_allclose(pre_emphasize(waveform, 0.5), [1.0, 1.5, 3.0])
    np.testing.assert_array_equal(pre_emphasize(waveform, 0.0), waveform)


def test_pre_emphasize_rejects_invalid_coefficient() -> None:
    with pytest.raises(ValueError, match="0 <= value < 1"):
        pre_emphasize(np.ones(3, dtype=np.float32), 1.0)


def test_smooth_frequency_bins_uses_circular_full_fft_neighbors() -> None:
    spectra = np.array([[3.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    smoothed = smooth_frequency_bins(spectra, 3)
    np.testing.assert_allclose(smoothed, [[1.0, 1.0, 0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(smooth_frequency_bins(spectra, 1), spectra)


def test_smooth_frequency_bins_rejects_even_width() -> None:
    with pytest.raises(ValueError, match="odd value"):
        smooth_frequency_bins(np.ones((2, 8), dtype=np.float32), 4)


def test_fit_prototypes_averages_file_vectors_not_pooled_frames() -> None:
    vectors = {
        label: [
            np.array([0.0, 2.0], dtype=np.float32),
            np.array([10.0, 6.0], dtype=np.float32),
        ]
        for label in LABELS
    }
    prototypes = fit_prototypes(vectors, expected_per_label=2)
    assert prototypes.shape == (5, 2)
    np.testing.assert_allclose(prototypes, np.tile([5.0, 4.0], (5, 1)))


def test_fit_prototypes_requires_the_official_count() -> None:
    vectors = {label: [np.ones(2, dtype=np.float32)] for label in LABELS}
    with pytest.raises(ValueError, match="expected 28"):
        fit_prototypes(vectors, expected_per_label=28)


def test_l2_normalize_removes_scale_but_preserves_direction() -> None:
    first = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    second = l2_normalize(np.array([6.0, 8.0], dtype=np.float32))
    np.testing.assert_allclose(first, [0.6, 0.8], rtol=1e-6)
    np.testing.assert_allclose(second, first, rtol=1e-6)
    assert np.linalg.norm(first) == pytest.approx(1.0)


def test_l2_normalizes_each_class_prototype() -> None:
    vectors = {
        label: [
            np.array([3.0, 4.0], dtype=np.float32),
            np.array([6.0, 8.0], dtype=np.float32),
        ]
        for label in LABELS
    }
    prototypes = fit_prototypes(vectors, expected_per_label=2, normalization="l2")
    np.testing.assert_allclose(np.linalg.norm(prototypes, axis=1), np.ones(5))


def test_predict_vector_uses_smallest_euclidean_distance() -> None:
    prototypes = np.array(
        [[0.0, 0.0], [2.0, 2.0], [4.0, 4.0], [6.0, 6.0], [8.0, 8.0]],
        dtype=np.float32,
    )
    predicted, distances = predict_vector(np.array([4.1, 3.9]), prototypes)
    assert predicted == "i"
    assert distances.shape == (5,)
    assert int(np.argmin(distances)) == 2


def test_one_real_train_file_produces_full_fft_512() -> None:
    rows = load_vowel_manifest(PROJECT_ROOT, compute_hash=False)
    row = next(row for row in rows if row.split == "train" and row.label == "a")
    feature = extract_file_vector(PROJECT_ROOT, row, 512)
    assert feature.vector.shape == (512,)
    assert feature.frame_count > 0
    assert feature.stable_start < feature.stable_end
    assert np.isfinite(feature.vector).all()

import json
from pathlib import Path

import numpy as np

from speechlab.evaluation.exports import export_environment, export_metrics
from speechlab.evaluation.metrics import (
    PredictionRecord,
    evaluate_predictions,
)
from speechlab.evaluation.plots import plot_confusion_matrix
from speechlab.features.cache import FeatureCache, feature_cache_key
from speechlab.models.prototypes import nearest_reference


def test_cache_key_is_stable_and_cache_round_trips(tmp_path: Path) -> None:
    config = {"n_fft": 512, "window": "hamming"}
    key = feature_cache_key("a" * 64, config, pipeline_version="0.1.0")
    assert key == feature_cache_key("a" * 64, config, pipeline_version="0.1.0")
    cache = FeatureCache(tmp_path)
    features = np.arange(12, dtype=np.float32).reshape(3, 4)
    cache.save(key, features, {"sample_id": "train/01MDA/a"})
    loaded = cache.load(key)
    assert loaded is not None
    loaded_features, metadata = loaded
    assert np.array_equal(loaded_features, features)
    assert metadata == {"sample_id": "train/01MDA/a"}


def test_distance_metrics_exports_and_plot(tmp_path: Path) -> None:
    label, distances = nearest_reference(
        np.array([1.0, 1.0]),
        np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]),
        ["a", "e", "i"],
    )
    assert label == "e"
    assert int(np.argmin(distances)) == 1

    records = [
        PredictionRecord("1", "s1", "a", "a"),
        PredictionRecord("2", "s2", "e", "a"),
        PredictionRecord("3", "s3", "i", None, status="error", error="bad wav"),
    ]
    metrics = evaluate_predictions(records, ["a", "e", "i"])
    assert metrics.n_expected == 3
    assert metrics.n_success == 2
    assert metrics.n_failed == 1
    assert metrics.n_correct == 1
    assert metrics.accuracy == 1 / 3
    assert metrics.confusion_matrix.sum() == 2

    metrics_path = export_metrics(tmp_path / "metrics.json", metrics)
    assert json.loads(metrics_path.read_text())["n_failed"] == 1
    environment_path = export_environment(tmp_path / "environment.json")
    assert json.loads(environment_path.read_text())["packages"]["numpy"]
    plot_path = plot_confusion_matrix(
        metrics.confusion_matrix, metrics.labels, tmp_path / "matrix.png"
    )
    assert plot_path.stat().st_size > 0

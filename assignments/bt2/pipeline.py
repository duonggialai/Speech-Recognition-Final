"""BT2-A baseline: 13-dimensional MFCC mean prototypes and Euclidean distance."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle
from sklearn.cluster import KMeans

from speechlab.config import load_config
from speechlab.data.manifest import ManifestRow, load_vowel_manifest, manifest_summary
from speechlab.evaluation.exports import export_environment, export_manifest
from speechlab.evaluation.metrics import MetricsBundle, PredictionRecord, evaluate_predictions
from speechlab.evaluation.plots import plot_confusion_matrix
from speechlab.features.mfcc import extract_mfcc
from speechlab.models.prototypes import nearest_reference
from speechlab.preprocessing.audio import load_audio
from speechlab.preprocessing.endpoint import EndpointConfig, detect_speech
from speechlab.preprocessing.framing import middle_third


TASK_ID = "bt2"
STATUS = "advanced_kmeans_implemented"
LABELS = ("a", "e", "i", "o", "u")


class BT2PipelineError(RuntimeError):
    """Raised when a BT2 run cannot satisfy the assignment contract."""


@dataclass(frozen=True)
class FileMFCCVector:
    sample_id: str
    path: str
    split: str
    speaker_id: str
    label: str
    frame_count: int
    speech_start: int
    speech_end: int
    stable_start: int
    stable_end: int
    frames: np.ndarray
    mean_vector: np.ndarray


@dataclass(frozen=True)
class FailureRow:
    sample_id: str
    path: str
    split: str
    speaker_id: str
    label: str
    error: str


@dataclass(frozen=True)
class BT2PredictionRow:
    sample_id: str
    path: str
    speaker_id: str
    true_label: str
    predicted_label: str | None
    distance_a: float | None
    distance_e: float | None
    distance_i: float | None
    distance_o: float | None
    distance_u: float | None
    correct: bool
    result: str
    frame_count: int | None
    speech_start: int | None
    speech_end: int | None
    stable_start: int | None
    stable_end: int | None
    status: str
    error: str

    def metric_record(self) -> PredictionRecord:
        return PredictionRecord(
            sample_id=self.sample_id,
            speaker_id=self.speaker_id,
            true_label=self.true_label,
            predicted_label=self.predicted_label,
            status=self.status,
            error=self.error,
        )


@dataclass(frozen=True)
class KMeansPredictionRow:
    sample_id: str
    path: str
    speaker_id: str
    true_label: str
    predicted_label: str | None
    predicted_centroid: int | None
    best_distance: float | None
    min_distance_a: float | None
    min_distance_e: float | None
    min_distance_i: float | None
    min_distance_o: float | None
    min_distance_u: float | None
    correct: bool
    result: str
    frame_count: int | None
    speech_start: int | None
    speech_end: int | None
    stable_start: int | None
    stable_end: int | None
    status: str
    error: str

    def metric_record(self) -> PredictionRecord:
        return PredictionRecord(
            sample_id=self.sample_id,
            speaker_id=self.speaker_id,
            true_label=self.true_label,
            predicted_label=self.predicted_label,
            status=self.status,
            error=self.error,
        )


@dataclass(frozen=True)
class KMeansModel:
    k: int
    centroids: np.ndarray
    cluster_sizes: np.ndarray
    inertia_by_label: tuple[float, ...]
    iterations_by_label: tuple[int, ...]


@dataclass(frozen=True)
class KMeansRunResult:
    k: int
    metrics: MetricsBundle
    output_dir: Path
    predictions: tuple[KMeansPredictionRow, ...]


def mean_mfcc_frames(frames: np.ndarray) -> np.ndarray:
    """Average MFCC frames inside one utterance (first averaging level)."""

    values = np.asarray(frames, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != 13:
        raise ValueError(f"expected non-empty MFCC matrix (M, 13), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("MFCC frames contain NaN or Inf")
    return np.ascontiguousarray(values.mean(axis=0), dtype=np.float32)


def fit_mean_prototypes(
    vectors_by_label: Mapping[str, Sequence[np.ndarray]],
    labels: Sequence[str] = LABELS,
    *,
    expected_per_label: int | None = None,
) -> np.ndarray:
    """Average equal-weight file vectors per vowel (second averaging level)."""

    label_tuple = tuple(labels)
    if len(label_tuple) != len(set(label_tuple)):
        raise ValueError("labels must be unique")
    unexpected = set(vectors_by_label) - set(label_tuple)
    if unexpected:
        raise ValueError(f"unexpected labels: {sorted(unexpected)}")

    prototypes: list[np.ndarray] = []
    for label in label_tuple:
        vectors = [
            np.asarray(vector, dtype=np.float64)
            for vector in vectors_by_label.get(label, ())
        ]
        if expected_per_label is not None and len(vectors) != expected_per_label:
            raise ValueError(
                f"label {label!r} has {len(vectors)} file vectors; "
                f"expected {expected_per_label}"
            )
        if not vectors:
            raise ValueError(f"label {label!r} has no file vectors")
        for vector in vectors:
            if vector.shape != (13,) or not np.isfinite(vector).all():
                raise ValueError(
                    f"label {label!r} has invalid MFCC vector shape/value"
                )
        prototypes.append(np.mean(np.stack(vectors), axis=0))
    return np.ascontiguousarray(np.stack(prototypes), dtype=np.float32)


def predict_mean_vector(
    vector: np.ndarray,
    prototypes: np.ndarray,
    labels: Sequence[str] = LABELS,
) -> tuple[str, np.ndarray]:
    """Return the nearest mean prototype and all five Euclidean distances."""

    return nearest_reference(vector, prototypes, labels)


def fit_kmeans_per_label(
    frames_by_label: Mapping[str, np.ndarray],
    k: int,
    labels: Sequence[str] = LABELS,
    *,
    seed: int = 42,
    n_init: int = 20,
    algorithm: str = "lloyd",
) -> KMeansModel:
    """Fit K centroids per vowel using every stable training MFCC frame."""

    if k < 2:
        raise ValueError("advanced BT2 requires k >= 2")
    if n_init < 1:
        raise ValueError("n_init must be positive")
    label_tuple = tuple(labels)
    unexpected = set(frames_by_label) - set(label_tuple)
    if unexpected:
        raise ValueError(f"unexpected labels: {sorted(unexpected)}")

    centroids: list[np.ndarray] = []
    cluster_sizes: list[np.ndarray] = []
    inertia: list[float] = []
    iterations: list[int] = []
    for label_index, label in enumerate(label_tuple):
        frames = np.asarray(frames_by_label.get(label), dtype=np.float64)
        if frames.ndim != 2 or frames.shape[1] != 13:
            raise ValueError(
                f"label {label!r} must have frame matrix (T, 13), got {frames.shape}"
            )
        if frames.shape[0] < k:
            raise ValueError(
                f"label {label!r} has {frames.shape[0]} frames, fewer than k={k}"
            )
        if not np.isfinite(frames).all():
            raise ValueError(f"label {label!r} contains NaN or Inf")
        estimator = KMeans(
            n_clusters=k,
            random_state=seed + label_index,
            n_init=n_init,
            algorithm=algorithm,
        )
        assignments = estimator.fit_predict(frames)
        centroids.append(estimator.cluster_centers_)
        cluster_sizes.append(np.bincount(assignments, minlength=k))
        inertia.append(float(estimator.inertia_))
        iterations.append(int(estimator.n_iter_))

    return KMeansModel(
        k=k,
        centroids=np.ascontiguousarray(np.stack(centroids), dtype=np.float32),
        cluster_sizes=np.ascontiguousarray(np.stack(cluster_sizes), dtype=np.int64),
        inertia_by_label=tuple(inertia),
        iterations_by_label=tuple(iterations),
    )


def predict_kmeans_vector(
    vector: np.ndarray,
    model: KMeansModel,
    labels: Sequence[str] = LABELS,
) -> tuple[str, int, np.ndarray, np.ndarray]:
    """Match one test vector against all 5*K centroids using Euclidean distance."""

    value = np.asarray(vector, dtype=np.float64)
    references = np.asarray(model.centroids, dtype=np.float64)
    label_tuple = tuple(labels)
    expected_shape = (len(label_tuple), model.k, 13)
    if value.shape != (13,):
        raise ValueError(f"expected test vector shape (13,), got {value.shape}")
    if references.shape != expected_shape:
        raise ValueError(
            f"expected centroid shape {expected_shape}, got {references.shape}"
        )
    if not np.isfinite(value).all() or not np.isfinite(references).all():
        raise ValueError("test vector or centroids contain NaN or Inf")

    all_distances = np.linalg.norm(references - value[None, None, :], axis=2)
    flat_index = int(np.argmin(all_distances))
    label_index, cluster_index = np.unravel_index(flat_index, all_distances.shape)
    minimum_by_label = all_distances.min(axis=1)
    return (
        label_tuple[int(label_index)],
        int(cluster_index) + 1,
        np.ascontiguousarray(minimum_by_label),
        np.ascontiguousarray(all_distances),
    )


def _endpoint_config(config: Mapping[str, Any]) -> EndpointConfig:
    endpoint = config["endpoint"]
    framing = config["framing"]
    return EndpointConfig(
        frame_length_ms=float(framing["frame_length_ms"]),
        hop_length_ms=float(framing["hop_length_ms"]),
        edge_fraction=float(endpoint["edge_fraction"]),
        noise_multiplier=float(endpoint["noise_multiplier"]),
        relative_floor=float(endpoint["relative_floor"]),
        minimum_speech_ms=float(endpoint["minimum_speech_ms"]),
        maximum_gap_ms=float(endpoint["maximum_gap_ms"]),
        padding_ms=float(endpoint["padding_ms"]),
    )


def extract_file_mfcc(
    project_root: str | Path,
    row: ManifestRow,
    config: Mapping[str, Any],
) -> FileMFCCVector:
    """Extract MFCC frames and one mean vector from a file's stable third."""

    root = Path(project_root).resolve()
    target_rate = int(config["audio"]["target_sample_rate"])
    audio = load_audio(root / row.path, target_sample_rate=target_rate)
    endpoint = detect_speech(audio.waveform, audio.sample_rate, _endpoint_config(config))
    if not endpoint.detected:
        raise BT2PipelineError(
            f"endpoint failed for {row.sample_id}: {endpoint.reason}"
        )
    if endpoint.start_sample is None or endpoint.end_sample is None:
        raise BT2PipelineError(f"endpoint returned no boundary for {row.sample_id}")

    stable_start, stable_end = middle_third(endpoint.start_sample, endpoint.end_sample)
    segment = audio.waveform[stable_start:stable_end]
    features = config["features"]
    framing = config["framing"]
    frames = extract_mfcc(
        segment,
        audio.sample_rate,
        n_mfcc=int(features["n_mfcc"]),
        n_fft=int(features["n_fft"]),
        frame_length_ms=float(framing["frame_length_ms"]),
        hop_length_ms=float(framing["hop_length_ms"]),
        window=str(framing["window"]),
        center=bool(framing["center"]),
        n_mels=int(features["n_mels"]),
        fmin=float(features["fmin"]),
        fmax=float(features["fmax"]),
        include_c0=bool(features["include_c0"]),
        replace_c0_with_log_energy=bool(features["replace_c0_with_log_energy"]),
    )
    vector = mean_mfcc_frames(frames)
    return FileMFCCVector(
        sample_id=row.sample_id,
        path=row.path,
        split=row.split,
        speaker_id=row.speaker_id,
        label=row.label,
        frame_count=int(frames.shape[0]),
        speech_start=endpoint.start_sample,
        speech_end=endpoint.end_sample,
        stable_start=stable_start,
        stable_end=stable_end,
        frames=frames,
        mean_vector=vector,
    )


def _extract_rows(
    project_root: Path,
    rows: Sequence[ManifestRow],
    config: Mapping[str, Any],
) -> tuple[list[FileMFCCVector], list[FailureRow]]:
    features: list[FileMFCCVector] = []
    failures: list[FailureRow] = []
    for row in rows:
        try:
            features.append(extract_file_mfcc(project_root, row, config))
        except Exception as exc:
            failures.append(
                FailureRow(
                    sample_id=row.sample_id,
                    path=row.path,
                    split=row.split,
                    speaker_id=row.speaker_id,
                    label=row.label,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return features, failures


def _write_csv(path: Path, rows: Sequence[object]) -> Path:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    dictionaries = [
        asdict(row) if is_dataclass(row) else dict(row) for row in rows
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dictionaries[0]))
        writer.writeheader()
        writer.writerows(dictionaries)
    return path


def _write_json(path: Path, payload: Mapping[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _feature_metadata(feature: FileMFCCVector) -> dict[str, object]:
    row: dict[str, object] = {
        "sample_id": feature.sample_id,
        "path": feature.path,
        "split": feature.split,
        "speaker_id": feature.speaker_id,
        "label": feature.label,
        "frame_count": feature.frame_count,
        "speech_start": feature.speech_start,
        "speech_end": feature.speech_end,
        "stable_start": feature.stable_start,
        "stable_end": feature.stable_end,
    }
    row.update(
        {f"mean_c{index}": float(value) for index, value in enumerate(feature.mean_vector)}
    )
    return row


def _write_prototypes(
    output_dir: Path,
    prototypes: np.ndarray,
    labels: Sequence[str],
) -> None:
    np.save(output_dir / "prototypes.npy", prototypes)
    rows: list[dict[str, object]] = []
    for label, vector in zip(labels, prototypes):
        row: dict[str, object] = {"label": label}
        row.update({f"c{index}": float(value) for index, value in enumerate(vector)})
        rows.append(row)
    _write_csv(output_dir / "prototypes.csv", rows)

    figure, axis = plt.subplots(figsize=(10, 5))
    coefficient_indices = np.arange(prototypes.shape[1])
    for label, vector in zip(labels, prototypes):
        axis.plot(coefficient_indices, vector, marker="o", label=f"/{label}/")
    axis.set_xticks(coefficient_indices)
    axis.set_xlabel("MFCC coefficient index")
    axis.set_ylabel("Mean coefficient value")
    axis.set_title("BT2 baseline - five mean MFCC prototypes")
    axis.grid(alpha=0.2)
    axis.legend(ncol=len(labels))
    figure.tight_layout()
    figure.savefig(output_dir / "prototypes.png", dpi=180)
    plt.close(figure)


def _write_kmeans_centroids(
    output_dir: Path,
    model: KMeansModel,
    labels: Sequence[str],
) -> None:
    """Persist all 5*K centroids and a readable five-panel visualization."""

    np.save(output_dir / "centroids.npy", model.centroids)
    rows: list[dict[str, object]] = []
    for label_index, label in enumerate(labels):
        for cluster_index in range(model.k):
            vector = model.centroids[label_index, cluster_index]
            row: dict[str, object] = {
                "label": label,
                "cluster": cluster_index + 1,
                "cluster_size_frames": int(
                    model.cluster_sizes[label_index, cluster_index]
                ),
                "label_inertia": model.inertia_by_label[label_index],
                "label_iterations": model.iterations_by_label[label_index],
            }
            row.update(
                {f"c{index}": float(value) for index, value in enumerate(vector)}
            )
            rows.append(row)
    _write_csv(output_dir / "centroids.csv", rows)

    figure, axes = plt.subplots(
        len(labels), 1, figsize=(11, 3 * len(labels)), sharex=True
    )
    coefficient_indices = np.arange(model.centroids.shape[2])
    for label_index, (label, axis) in enumerate(zip(labels, axes)):
        for cluster_index, vector in enumerate(model.centroids[label_index]):
            size = int(model.cluster_sizes[label_index, cluster_index])
            axis.plot(
                coefficient_indices,
                vector,
                marker="o",
                label=f"C{cluster_index + 1} ({size} frames)",
            )
        axis.set_ylabel(f"/{label}/")
        axis.grid(alpha=0.2)
        axis.legend(ncol=model.k, fontsize=8, loc="upper right")
    axes[-1].set_xticks(coefficient_indices)
    axes[-1].set_xlabel("MFCC coefficient index")
    figure.suptitle(f"BT2 advanced - {len(labels)} vowels x {model.k} centroids")
    figure.tight_layout()
    figure.savefig(output_dir / "centroids.png", dpi=180)
    plt.close(figure)


def confusion_highlights(
    matrix: np.ndarray,
    labels: Sequence[str] = LABELS,
) -> dict[str, object]:
    """Find the most-correct vowel and the vowel with most total errors."""

    values = np.asarray(matrix, dtype=np.int64)
    label_tuple = tuple(labels)
    expected_shape = (len(label_tuple), len(label_tuple))
    if values.shape != expected_shape:
        raise ValueError(f"expected confusion matrix {expected_shape}, got {values.shape}")
    diagonal = np.diag(values)
    correct_index = int(np.argmax(diagonal))
    off_diagonal = values.copy()
    np.fill_diagonal(off_diagonal, 0)
    errors_by_true_label = off_diagonal.sum(axis=1)
    misrecognized_index = int(np.argmax(errors_by_true_label))
    error_flat_index = int(np.argmax(off_diagonal))
    error_true, error_predicted = np.unravel_index(
        error_flat_index, off_diagonal.shape
    )
    return {
        "most_correct": {
            "label": label_tuple[correct_index],
            "count": int(diagonal[correct_index]),
            "cell": [correct_index, correct_index],
        },
        "most_misrecognized": {
            "label": label_tuple[misrecognized_index],
            "total_errors": int(errors_by_true_label[misrecognized_index]),
            "row": misrecognized_index,
        },
        "largest_confusion_pair": {
            "true_label": label_tuple[int(error_true)],
            "predicted_label": label_tuple[int(error_predicted)],
            "count": int(off_diagonal[error_true, error_predicted]),
            "cell": [int(error_true), int(error_predicted)],
        },
    }


def _plot_highlighted_confusion(
    matrix: np.ndarray,
    labels: Sequence[str],
    path: Path,
    *,
    k: int,
) -> dict[str, object]:
    highlights = confusion_highlights(matrix, labels)
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=[f"/{label}/" for label in labels],
        yticklabels=[f"/{label}/" for label in labels],
        xlabel="Predicted label",
        ylabel="True label",
        title=f"BT2 advanced - best observed K={k}",
    )
    threshold = float(np.max(matrix)) / 2.0 if np.size(matrix) else 0.0
    for row_index in range(len(labels)):
        for column_index in range(len(labels)):
            value = int(matrix[row_index, column_index])
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    correct_row, correct_column = highlights["most_correct"]["cell"]
    error_row = int(highlights["most_misrecognized"]["row"])
    axis.add_patch(
        Rectangle(
            (correct_column - 0.5, correct_row - 0.5),
            1,
            1,
            fill=False,
            edgecolor="limegreen",
            linewidth=4,
            label="Most correct",
        )
    )
    if highlights["most_misrecognized"]["total_errors"] > 0:
        axis.add_patch(
            Rectangle(
                (-0.5, error_row - 0.5),
                len(labels),
                1,
                fill=False,
                edgecolor="red",
                linewidth=4,
                label="Most misrecognized vowel",
            )
        )
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return highlights


def _write_accuracy_by_k(
    output_dir: Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    _write_csv(output_dir / "accuracy_by_k.csv", rows)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    k_values = [int(row["k"]) for row in rows]
    percentages = [100.0 * float(row["accuracy"]) for row in rows]
    axis.plot(k_values, percentages, marker="o", linewidth=2)
    for k, percentage in zip(k_values, percentages):
        axis.annotate(
            f"{percentage:.2f}%",
            (k, percentage),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
        )
    axis.set_xticks(k_values)
    axis.set_xlabel("Number of clusters per vowel (K)")
    axis.set_ylabel("Test accuracy (%)")
    axis.set_title("BT2 advanced - accuracy by K (N_MFCC=13)")
    axis.grid(alpha=0.25)
    lower = max(0.0, min(percentages) - 10.0)
    axis.set_ylim(lower, min(100.0, max(percentages) + 6.0))
    figure.tight_layout()
    figure.savefig(output_dir / "accuracy_by_k.png", dpi=180)
    plt.close(figure)


def _write_confusion_csv(
    path: Path, matrix: np.ndarray, labels: Sequence[str]
) -> Path:
    rows: list[dict[str, object]] = []
    for label, values in zip(labels, matrix):
        row: dict[str, object] = {"true_label": label}
        row.update(
            {
                f"predicted_{prediction}": int(value)
                for prediction, value in zip(labels, values)
            }
        )
        rows.append(row)
    return _write_csv(path, rows)


def _per_label_metrics(
    predictions: Sequence[BT2PredictionRow | KMeansPredictionRow],
    metrics: MetricsBundle,
) -> tuple[dict[str, object], ...]:
    totals = Counter(row.true_label for row in predictions)
    failed = Counter(row.true_label for row in predictions if row.status != "ok")
    rows: list[dict[str, object]] = []
    for index, label in enumerate(metrics.labels):
        matrix_row = metrics.confusion_matrix[index]
        off_diagonal = matrix_row.copy()
        off_diagonal[index] = 0
        confused_index = int(np.argmax(off_diagonal))
        confused_count = int(off_diagonal[confused_index])
        correct = int(matrix_row[index])
        total = int(totals[label])
        rows.append(
            {
                "label": label,
                "n_expected": total,
                "n_correct": correct,
                "n_failed": int(failed[label]),
                "accuracy": correct / total if total else 0.0,
                "most_confused_with": metrics.labels[confused_index]
                if confused_count
                else "",
                "most_confused_count": confused_count,
            }
        )
    return tuple(rows)


def _run_baseline(
    project_root: Path,
    rows: Sequence[ManifestRow],
    config: Mapping[str, Any],
    output_dir: Path,
) -> MetricsBundle:
    output_dir.mkdir(parents=True, exist_ok=False)
    labels = tuple(config["evaluation"]["label_order"])
    if labels != LABELS:
        raise BT2PipelineError(f"BT2 label order must be {LABELS}, got {labels}")
    train_rows = [row for row in rows if row.split == "train"]
    test_rows = [row for row in rows if row.split == "test"]
    expected_train = int(config["data"]["vowels"]["expected_files_by_split"]["train"])
    expected_test = int(config["data"]["vowels"]["expected_files_by_split"]["test"])
    if len(train_rows) != expected_train or len(test_rows) != expected_test:
        raise BT2PipelineError(
            f"manifest count mismatch: train={len(train_rows)}, test={len(test_rows)}"
        )

    train_features, train_failures = _extract_rows(project_root, train_rows, config)
    if train_features:
        _write_csv(
            output_dir / "train_features.csv",
            [_feature_metadata(feature) for feature in train_features],
        )
    if train_failures:
        _write_csv(output_dir / "train_failures.csv", train_failures)
        raise BT2PipelineError(
            f"{len(train_failures)} train files failed; prototype training aborted"
        )

    vectors_by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    for feature in train_features:
        vectors_by_label[feature.label].append(feature.mean_vector)
    prototypes = fit_mean_prototypes(
        vectors_by_label,
        labels,
        expected_per_label=expected_train // len(labels),
    )
    _write_prototypes(output_dir, prototypes, labels)

    predictions: list[BT2PredictionRow] = []
    for row in test_rows:
        try:
            feature = extract_file_mfcc(project_root, row, config)
            predicted, distances = predict_mean_vector(
                feature.mean_vector, prototypes, labels
            )
            predictions.append(
                BT2PredictionRow(
                    sample_id=row.sample_id,
                    path=row.path,
                    speaker_id=row.speaker_id,
                    true_label=row.label,
                    predicted_label=predicted,
                    distance_a=float(distances[0]),
                    distance_e=float(distances[1]),
                    distance_i=float(distances[2]),
                    distance_o=float(distances[3]),
                    distance_u=float(distances[4]),
                    correct=predicted == row.label,
                    result="Đúng" if predicted == row.label else "Sai",
                    frame_count=feature.frame_count,
                    speech_start=feature.speech_start,
                    speech_end=feature.speech_end,
                    stable_start=feature.stable_start,
                    stable_end=feature.stable_end,
                    status="ok",
                    error="",
                )
            )
        except Exception as exc:
            predictions.append(
                BT2PredictionRow(
                    sample_id=row.sample_id,
                    path=row.path,
                    speaker_id=row.speaker_id,
                    true_label=row.label,
                    predicted_label=None,
                    distance_a=None,
                    distance_e=None,
                    distance_i=None,
                    distance_o=None,
                    distance_u=None,
                    correct=False,
                    result="Sai",
                    frame_count=None,
                    speech_start=None,
                    speech_end=None,
                    stable_start=None,
                    stable_end=None,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    _write_csv(output_dir / "predictions.csv", predictions)
    metrics = evaluate_predictions(
        [prediction.metric_record() for prediction in predictions], labels
    )
    _write_json(output_dir / "metrics.json", metrics.to_dict())
    _write_confusion_csv(
        output_dir / "confusion_matrix.csv", metrics.confusion_matrix, labels
    )
    plot_confusion_matrix(
        metrics.confusion_matrix,
        labels,
        output_dir / "confusion_matrix.png",
        title="BT2 MFCC baseline K=1",
    )
    _write_csv(
        output_dir / "per_label_metrics.csv",
        _per_label_metrics(predictions, metrics),
    )
    return metrics


def _write_prediction_table_images(
    output_dir: Path,
    predictions: Sequence[KMeansPredictionRow],
    labels: Sequence[str],
    *,
    k: int,
) -> None:
    """Render the best-K per-file predictions as five readable PNG tables."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for label in labels:
        selected = [row for row in predictions if row.true_label == label]
        table_rows = [
            [
                index,
                f"{row.speaker_id}/{row.true_label}.wav",
                f"/{row.true_label}/",
                f"/{row.predicted_label}/" if row.predicted_label else "-",
                row.result,
            ]
            for index, row in enumerate(selected, start=1)
        ]
        figure_height = max(5.0, 1.15 + 0.48 * len(table_rows))
        figure, axis = plt.subplots(figsize=(11, figure_height))
        axis.axis("off")
        table = axis.table(
            cellText=table_rows,
            colLabels=("STT", "File test", "Nhãn thật", "Dự đoán", "Kết quả"),
            cellLoc="center",
            colLoc="center",
            colWidths=(0.07, 0.38, 0.16, 0.16, 0.16),
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.0, 1.45)
        for column_index in range(5):
            table[(0, column_index)].set_facecolor("#D9EAF7")
            table[(0, column_index)].set_text_props(weight="bold")
        for row_index, prediction in enumerate(selected, start=1):
            table[(row_index, 4)].set_facecolor(
                "#C6EFCE" if prediction.correct else "#FFC7CE"
            )
            table[(row_index, 4)].set_text_props(weight="bold")
        correct = sum(row.correct for row in selected)
        axis.set_title(
            f"BT2 K={k} - dự đoán các file /{label}/ "
            f"({correct}/{len(selected)} đúng)",
            fontsize=14,
            pad=18,
        )
        figure.tight_layout()
        figure.savefig(output_dir / f"predictions_{label}.png", dpi=180)
        plt.close(figure)


def _run_kmeans_configuration(
    model: KMeansModel,
    labels: Sequence[str],
    test_rows: Sequence[ManifestRow],
    test_features_by_id: Mapping[str, FileMFCCVector],
    test_failures_by_id: Mapping[str, FailureRow],
    output_dir: Path,
    *,
    seed: int,
    n_init: int,
    algorithm: str,
) -> KMeansRunResult:
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_kmeans_centroids(output_dir, model, labels)
    _write_json(
        output_dir / "model_config.json",
        {
            "type": "kmeans_per_vowel_on_all_stable_frames",
            "n_mfcc": 13,
            "k": model.k,
            "total_centroids": len(labels) * model.k,
            "seed": seed,
            "label_seed_policy": "seed + label_index",
            "n_init": n_init,
            "algorithm": algorithm,
            "distance": "euclidean",
            "decision": "minimum among all 5*K distances",
            "inertia_by_label": {
                label: model.inertia_by_label[index]
                for index, label in enumerate(labels)
            },
            "iterations_by_label": {
                label: model.iterations_by_label[index]
                for index, label in enumerate(labels)
            },
            "cluster_sizes_by_label": {
                label: model.cluster_sizes[index].tolist()
                for index, label in enumerate(labels)
            },
        },
    )

    predictions: list[KMeansPredictionRow] = []
    all_distance_rows: list[dict[str, object]] = []
    for row in test_rows:
        feature = test_features_by_id.get(row.sample_id)
        if feature is None:
            failure = test_failures_by_id[row.sample_id]
            prediction = KMeansPredictionRow(
                sample_id=row.sample_id,
                path=row.path,
                speaker_id=row.speaker_id,
                true_label=row.label,
                predicted_label=None,
                predicted_centroid=None,
                best_distance=None,
                min_distance_a=None,
                min_distance_e=None,
                min_distance_i=None,
                min_distance_o=None,
                min_distance_u=None,
                correct=False,
                result="Sai",
                frame_count=None,
                speech_start=None,
                speech_end=None,
                stable_start=None,
                stable_end=None,
                status="error",
                error=failure.error,
            )
            distance_row: dict[str, object] = {
                "sample_id": row.sample_id,
                "true_label": row.label,
                "predicted_label": "",
                "predicted_centroid": "",
                "correct": False,
                "result": "Sai",
                "status": "error",
            }
            for label in labels:
                for cluster_index in range(model.k):
                    distance_row[f"distance_{label}_c{cluster_index + 1}"] = ""
        else:
            predicted, centroid, minimum_by_label, all_distances = (
                predict_kmeans_vector(feature.mean_vector, model, labels)
            )
            best_distance = float(np.min(all_distances))
            correct = predicted == row.label
            prediction = KMeansPredictionRow(
                sample_id=row.sample_id,
                path=row.path,
                speaker_id=row.speaker_id,
                true_label=row.label,
                predicted_label=predicted,
                predicted_centroid=centroid,
                best_distance=best_distance,
                min_distance_a=float(minimum_by_label[0]),
                min_distance_e=float(minimum_by_label[1]),
                min_distance_i=float(minimum_by_label[2]),
                min_distance_o=float(minimum_by_label[3]),
                min_distance_u=float(minimum_by_label[4]),
                correct=correct,
                result="Đúng" if correct else "Sai",
                frame_count=feature.frame_count,
                speech_start=feature.speech_start,
                speech_end=feature.speech_end,
                stable_start=feature.stable_start,
                stable_end=feature.stable_end,
                status="ok",
                error="",
            )
            distance_row = {
                "sample_id": row.sample_id,
                "true_label": row.label,
                "predicted_label": predicted,
                "predicted_centroid": centroid,
                "correct": correct,
                "result": "Đúng" if correct else "Sai",
                "status": "ok",
            }
            for label_index, label in enumerate(labels):
                for cluster_index in range(model.k):
                    distance_row[f"distance_{label}_c{cluster_index + 1}"] = float(
                        all_distances[label_index, cluster_index]
                    )
        predictions.append(prediction)
        all_distance_rows.append(distance_row)

    _write_csv(output_dir / "predictions.csv", predictions)
    _write_csv(output_dir / "all_centroid_distances.csv", all_distance_rows)
    metrics = evaluate_predictions(
        [prediction.metric_record() for prediction in predictions], labels
    )
    _write_json(output_dir / "metrics.json", metrics.to_dict())
    _write_confusion_csv(
        output_dir / "confusion_matrix.csv", metrics.confusion_matrix, labels
    )
    plot_confusion_matrix(
        metrics.confusion_matrix,
        labels,
        output_dir / "confusion_matrix.png",
        title=f"BT2 advanced K={model.k}",
    )
    _write_csv(
        output_dir / "per_label_metrics.csv",
        _per_label_metrics(predictions, metrics),
    )
    return KMeansRunResult(
        k=model.k,
        metrics=metrics,
        output_dir=output_dir,
        predictions=tuple(predictions),
    )


def _run_advanced_kmeans(
    project_root: Path,
    rows: Sequence[ManifestRow],
    config: Mapping[str, Any],
    run_dir: Path,
    log: Any,
) -> tuple[tuple[KMeansRunResult, ...], KMeansRunResult]:
    labels = tuple(config["evaluation"]["label_order"])
    train_rows = [row for row in rows if row.split == "train"]
    test_rows = [row for row in rows if row.split == "test"]
    train_features, train_failures = _extract_rows(project_root, train_rows, config)
    test_features, test_failures = _extract_rows(project_root, test_rows, config)
    if train_failures:
        _write_csv(run_dir / "advanced_train_failures.csv", train_failures)
        raise BT2PipelineError(
            f"{len(train_failures)} train files failed; K-means training aborted"
        )
    if test_failures:
        _write_csv(run_dir / "advanced_test_failures.csv", test_failures)
    _write_csv(
        run_dir / "advanced_train_features.csv",
        [_feature_metadata(feature) for feature in train_features],
    )
    _write_csv(
        run_dir / "advanced_test_features.csv",
        [_feature_metadata(feature) for feature in test_features],
    )

    frames_by_label: dict[str, np.ndarray] = {}
    frame_counts: dict[str, int] = {}
    for label in labels:
        matrices = [feature.frames for feature in train_features if feature.label == label]
        if not matrices:
            raise BT2PipelineError(f"no training MFCC frames for label {label!r}")
        frames_by_label[label] = np.ascontiguousarray(np.concatenate(matrices, axis=0))
        frame_counts[label] = int(frames_by_label[label].shape[0])
    _write_json(
        run_dir / "advanced_training_frame_counts.json",
        {
            "n_mfcc": 13,
            "fit_scope": "all stable frames from all 28 training speakers",
            "frames_by_label": frame_counts,
            "total_frames": sum(frame_counts.values()),
        },
    )

    advanced = config["advanced"]
    k_values = tuple(int(value) for value in advanced["k"])
    if k_values != (2, 3, 4, 5):
        raise BT2PipelineError(f"official advanced K values must be (2,3,4,5), got {k_values}")
    seed = int(config["project"]["seed"])
    n_init = int(advanced["n_init"])
    algorithm = str(advanced["algorithm"])
    test_features_by_id = {feature.sample_id: feature for feature in test_features}
    test_failures_by_id = {failure.sample_id: failure for failure in test_failures}

    results: list[KMeansRunResult] = []
    accuracy_rows: list[dict[str, object]] = []
    for k in k_values:
        log(f"fit K-means K={k}: 5 vowels x {k} centroids")
        model = fit_kmeans_per_label(
            frames_by_label,
            k,
            labels,
            seed=seed,
            n_init=n_init,
            algorithm=algorithm,
        )
        result = _run_kmeans_configuration(
            model,
            labels,
            test_rows,
            test_features_by_id,
            test_failures_by_id,
            run_dir / f"k_{k}",
            seed=seed,
            n_init=n_init,
            algorithm=algorithm,
        )
        results.append(result)
        accuracy_rows.append(
            {
                "n_mfcc": 13,
                "k": k,
                "centroids_per_vowel": k,
                "total_centroids": len(labels) * k,
                "n_expected": result.metrics.n_expected,
                "n_success": result.metrics.n_success,
                "n_failed": result.metrics.n_failed,
                "n_correct": result.metrics.n_correct,
                "accuracy": result.metrics.accuracy,
                "accuracy_percent": 100.0 * result.metrics.accuracy,
            }
        )
        log(
            f"finish K={k}: correct={result.metrics.n_correct}/"
            f"{result.metrics.n_expected}, accuracy={result.metrics.accuracy:.6f}, "
            f"failed={result.metrics.n_failed}"
        )

    _write_accuracy_by_k(run_dir, accuracy_rows)
    best = max(results, key=lambda result: (result.metrics.accuracy, -result.k))
    highlights = _plot_highlighted_confusion(
        best.metrics.confusion_matrix,
        labels,
        run_dir / "best_confusion_matrix.png",
        k=best.k,
    )
    _write_confusion_csv(
        run_dir / "best_confusion_matrix.csv",
        best.metrics.confusion_matrix,
        labels,
    )
    _write_json(
        run_dir / "best_k_summary.json",
        {
            "selection_purpose": "reporting required confusion matrix only",
            "selection_source": "highest observed official test accuracy among fixed K=2,3,4,5",
            "tie_break": "smallest K",
            "not_used_for": "tuning preprocessing, seed, thresholds, or retraining",
            "n_mfcc": 13,
            "best_k": best.k,
            **best.metrics.to_dict(),
            "highlights": highlights,
        },
    )
    shutil.copyfile(best.output_dir / "predictions.csv", run_dir / "best_predictions.csv")
    shutil.copyfile(
        best.output_dir / "all_centroid_distances.csv",
        run_dir / "best_all_centroid_distances.csv",
    )
    shutil.copyfile(best.output_dir / "centroids.csv", run_dir / "best_centroids.csv")
    shutil.copyfile(best.output_dir / "centroids.npy", run_dir / "best_centroids.npy")
    shutil.copyfile(best.output_dir / "centroids.png", run_dir / "best_centroids.png")
    _write_prediction_table_images(
        run_dir / "best_prediction_tables",
        best.predictions,
        labels,
        k=best.k,
    )
    return tuple(results), best


def run_bt2(
    project_root: str | Path,
    config_path: str | Path = "assignments/bt2/config.yaml",
    *,
    output_root: str | Path = "assignments/bt2/results",
    run_id: str | None = None,
    mode: str = "baseline",
) -> Path:
    """Run the baseline or the complete advanced K-means BT2 pipeline."""

    root = Path(project_root).resolve()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config = deepcopy(load_config(config_file, project_root=root))
    if int(config["features"]["n_mfcc"]) != 13:
        raise BT2PipelineError("BT2 requires exactly 13 MFCC coefficients")
    if mode not in {"baseline", "advanced"}:
        raise BT2PipelineError(f"unsupported BT2 mode: {mode!r}")

    output_base = Path(output_root)
    if not output_base.is_absolute():
        output_base = root / output_base
    resolved_run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = output_base / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "logs" / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        print(message)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    run_config = deepcopy(config)
    run_config["run"] = {
        "run_id": resolved_run_id,
        "mode": mode,
        "stage": "advanced K-means K=2,3,4,5" if mode == "advanced" else "basic BT2 baseline only",
        "seed": int(config["project"]["seed"]),
        "failed_test_policy": "failed files count as incorrect",
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(run_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    export_environment(run_dir / "environment.json")

    vowels = config["data"]["vowels"]
    rows = load_vowel_manifest(
        root,
        vowels["split_manifest"],
        expected_files_by_split=vowels["expected_files_by_split"],
        expected_speakers_by_split=vowels["expected_speakers_by_split"],
    )
    dataset_summary = manifest_summary(rows)
    export_manifest(run_dir / "dataset_manifest.csv", rows)
    shutil.copyfile(root / vowels["split_manifest"], run_dir / "split_manifest.csv")
    _write_json(run_dir / "dataset_summary.json", dataset_summary)

    log(f"BT2 mode={mode} run_id={resolved_run_id}")
    log(
        "stage=complete K-means K=2,3,4,5"
        if mode == "advanced"
        else "stage=basic MFCC mean-prototype baseline only"
    )
    log(f"seed={config['project']['seed']}")
    log(f"dataset train={dataset_summary['train']} test={dataset_summary['test']}")
    try:
        baseline_metrics = _run_baseline(
            root,
            rows,
            config,
            run_dir / "baseline_k1",
        )
        log(
            f"finish baseline: correct={baseline_metrics.n_correct}/"
            f"{baseline_metrics.n_expected}, accuracy={baseline_metrics.accuracy:.6f}, "
            f"failed={baseline_metrics.n_failed}"
        )
        advanced_results: tuple[KMeansRunResult, ...] = ()
        best_result: KMeansRunResult | None = None
        if mode == "advanced":
            advanced_results, best_result = _run_advanced_kmeans(
                root, rows, config, run_dir, log
            )
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise

    summary: dict[str, object] = {
        "task": TASK_ID,
        "run_id": resolved_run_id,
        "mode": mode,
        "stage": "advanced K-means K=2,3,4,5" if mode == "advanced" else "basic BT2 baseline only",
        "status": "PASS",
        "n_mfcc": 13,
        "baseline": baseline_metrics.to_dict(),
        "advanced_kmeans_status": "complete" if mode == "advanced" else "not_run",
    }
    if mode == "baseline":
        summary.update(baseline_metrics.to_dict())
    else:
        assert best_result is not None
        summary["accuracy_by_k"] = {
            str(result.k): result.metrics.accuracy for result in advanced_results
        }
        summary["best_k"] = best_result.k
        summary["best_k_metrics"] = best_result.metrics.to_dict()
    _write_json(run_dir / "summary.json", summary)
    lines = [
        "# BT2 run summary",
        "",
        f"- Mode: {mode}",
        "- Status: PASS",
        f"- Dataset: train={dataset_summary['train']}, test={dataset_summary['test']}",
        "- Feature: 13 MFCC coefficients including C0",
        "- Failed-file policy: failed test files count as incorrect",
        f"- Baseline: {baseline_metrics.n_correct}/{baseline_metrics.n_expected} = "
        f"{baseline_metrics.accuracy:.6f}",
    ]
    if mode == "advanced":
        assert best_result is not None
        lines.extend(["", "## Advanced K-means", ""])
        lines.extend(
            "- K={k}: {correct}/{expected} = {accuracy:.6f}, failed={failed}".format(
                k=result.k,
                correct=result.metrics.n_correct,
                expected=result.metrics.n_expected,
                accuracy=result.metrics.accuracy,
                failed=result.metrics.n_failed,
            )
            for result in advanced_results
        )
        lines.append(
            f"- Best observed K for required reporting: K={best_result.k}"
        )
    else:
        lines.append("- Advanced K-means K=2,3,4,5: not run")
    (run_dir / "RUN_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    if mode == "advanced":
        assert best_result is not None
        log(
            f"PASS: advanced complete; best observed K={best_result.k}, "
            f"accuracy={best_result.metrics.accuracy:.6f}, "
            f"failed={best_result.metrics.n_failed}"
        )
    else:
        log(
            f"PASS: baseline accuracy={baseline_metrics.accuracy:.6f}, "
            f"failed={baseline_metrics.n_failed}"
        )
    return run_dir


def run_bt2_baseline(
    project_root: str | Path,
    config_path: str | Path = "assignments/bt2/config.yaml",
    *,
    output_root: str | Path = "assignments/bt2/results",
    run_id: str | None = None,
) -> Path:
    """Alias for the basic BT2 baseline run."""

    return run_bt2(
        project_root,
        config_path,
        output_root=output_root,
        run_id=run_id,
        mode="baseline",
    )


def run_bt2_advanced(
    project_root: str | Path,
    config_path: str | Path = "assignments/bt2/config.yaml",
    *,
    output_root: str | Path = "assignments/bt2/results",
    run_id: str | None = None,
) -> Path:
    """Run baseline plus all official advanced K-means configurations."""

    return run_bt2(
        project_root,
        config_path,
        output_root=output_root,
        run_id=run_id,
        mode="advanced",
    )

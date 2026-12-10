"""Baseline BT1: full FFT prototypes and Euclidean vowel recognition."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import yaml

from speechlab.config import load_config
from speechlab.data.manifest import ManifestRow, load_vowel_manifest, manifest_summary
from speechlab.evaluation.exports import export_environment, export_manifest
from speechlab.evaluation.metrics import MetricsBundle, PredictionRecord, evaluate_predictions
from speechlab.evaluation.plots import plot_confusion_matrix
from speechlab.features.fft import extract_fft
from speechlab.models.prototypes import nearest_reference
from speechlab.preprocessing.audio import load_audio
from speechlab.preprocessing.endpoint import EndpointConfig, detect_speech
from speechlab.preprocessing.framing import FramingConfig, frame_signal, middle_third


TASK_ID = "bt1"
STATUS = "baseline_implemented"
LABELS = ("a", "e", "i", "o", "u")


class BT1PipelineError(RuntimeError):
    """Raised when a BT1 run cannot satisfy the assignment contract."""


@dataclass(frozen=True)
class FileFFTVector:
    sample_id: str
    path: str
    split: str
    speaker_id: str
    label: str
    n_fft: int
    frame_count: int
    speech_start: int
    speech_end: int
    stable_start: int
    stable_end: int
    vector: np.ndarray


@dataclass(frozen=True)
class FailureRow:
    sample_id: str
    path: str
    split: str
    speaker_id: str
    label: str
    error: str


@dataclass(frozen=True)
class BT1PredictionRow:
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
class FFTResult:
    n_fft: int
    metrics: MetricsBundle
    output_dir: Path
    train_frame_min: int
    train_frame_max: int
    test_frame_min: int | None
    test_frame_max: int | None
    per_label_rows: tuple[dict[str, object], ...]


def mean_frame_spectra(spectra: np.ndarray) -> np.ndarray:
    """Average FFT vectors inside one file (first averaging level)."""

    values = np.asarray(spectra, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"expected non-empty 2-D spectra, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("spectra contain NaN or Inf")
    return np.ascontiguousarray(values.mean(axis=0), dtype=np.float32)


def transform_magnitude(spectra: np.ndarray, method: str = "linear") -> np.ndarray:
    """Apply a pointwise transform to non-negative FFT magnitudes."""

    values = np.asarray(spectra, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"expected non-empty 2-D spectra, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("spectra contain NaN or Inf")
    if np.any(values < 0):
        raise ValueError("magnitude spectra must be non-negative")
    if method == "linear":
        return np.ascontiguousarray(values)
    if method == "log1p":
        return np.ascontiguousarray(np.log1p(values), dtype=np.float32)
    raise ValueError(f"unsupported magnitude transform: {method}")


def pre_emphasize(waveform: np.ndarray, coefficient: float = 0.0) -> np.ndarray:
    """Apply first-order pre-emphasis while preserving the first sample."""

    values = np.asarray(waveform, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"expected one finite non-empty waveform, got {values.shape}")
    if not 0.0 <= coefficient < 1.0:
        raise ValueError("pre-emphasis coefficient must satisfy 0 <= value < 1")
    if coefficient == 0.0:
        return np.ascontiguousarray(values)
    emphasized = np.empty_like(values)
    emphasized[0] = values[0]
    emphasized[1:] = values[1:] - coefficient * values[:-1]
    return np.ascontiguousarray(emphasized)


def smooth_frequency_bins(spectra: np.ndarray, bins: int = 1) -> np.ndarray:
    """Circular moving-average smoothing along the full-FFT frequency axis."""

    values = np.asarray(spectra, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"expected non-empty 2-D spectra, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("spectra contain NaN or Inf")
    if bins < 1 or bins % 2 == 0 or bins > values.shape[1]:
        raise ValueError(
            "frequency smoothing bins must be an odd value between 1 and N_FFT"
        )
    if bins == 1:
        return np.ascontiguousarray(values)
    radius = bins // 2
    smoothed = np.zeros_like(values)
    for offset in range(-radius, radius + 1):
        smoothed += np.roll(values, shift=offset, axis=1)
    smoothed /= float(bins)
    return np.ascontiguousarray(smoothed)


def l2_normalize(vector: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Scale one finite feature vector to unit Euclidean norm."""

    values = np.asarray(vector, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"expected one finite non-empty vector, got {values.shape}")
    norm = float(np.linalg.norm(values))
    if norm <= eps:
        raise ValueError("cannot L2-normalize a zero or near-zero vector")
    return np.ascontiguousarray(values / norm, dtype=np.float32)


def fit_prototypes(
    vectors_by_label: Mapping[str, Sequence[np.ndarray]],
    labels: Sequence[str] = LABELS,
    *,
    expected_per_label: int | None = None,
    normalization: str = "none",
) -> np.ndarray:
    """Average equal-weight file vectors per vowel (second averaging level)."""

    label_tuple = tuple(labels)
    if len(label_tuple) != len(set(label_tuple)):
        raise ValueError("labels must be unique")
    unexpected = set(vectors_by_label) - set(label_tuple)
    if unexpected:
        raise ValueError(f"unexpected labels: {sorted(unexpected)}")

    prototypes: list[np.ndarray] = []
    vector_size: int | None = None
    for label in label_tuple:
        vectors = [
            np.asarray(value, dtype=np.float64)
            for value in vectors_by_label.get(label, ())
        ]
        if expected_per_label is not None and len(vectors) != expected_per_label:
            raise ValueError(
                f"label {label!r} has {len(vectors)} file vectors; "
                f"expected {expected_per_label}"
            )
        if not vectors:
            raise ValueError(f"label {label!r} has no file vectors")
        for vector in vectors:
            if vector.ndim != 1 or vector.size == 0:
                raise ValueError(f"label {label!r} has invalid vector shape {vector.shape}")
            if not np.isfinite(vector).all():
                raise ValueError(f"label {label!r} contains NaN or Inf")
            if vector_size is None:
                vector_size = int(vector.size)
            elif vector.size != vector_size:
                raise ValueError("file vectors do not share one FFT dimension")
        prototype = np.mean(np.stack(vectors), axis=0)
        if normalization == "l2":
            prototype = l2_normalize(prototype)
        elif normalization != "none":
            raise ValueError(f"unsupported normalization: {normalization}")
        prototypes.append(prototype)
    return np.ascontiguousarray(np.stack(prototypes), dtype=np.float32)


def predict_vector(
    vector: np.ndarray,
    prototypes: np.ndarray,
    labels: Sequence[str] = LABELS,
) -> tuple[str, np.ndarray]:
    """Return the nearest vowel prototype and all Euclidean distances."""

    return nearest_reference(vector, prototypes, labels)


def extract_file_vector(
    project_root: str | Path,
    row: ManifestRow,
    n_fft: int,
    *,
    target_sample_rate: int = 16000,
    endpoint_config: EndpointConfig | None = None,
    framing_config: FramingConfig | None = None,
    pre_emphasis: float = 0.0,
    magnitude_transform: str = "linear",
    frequency_smoothing_bins: int = 1,
    normalization: str = "none",
) -> FileFFTVector:
    """Extract one equal-weight FFT vector from the stable third of one WAV."""

    root = Path(project_root).resolve()
    audio = load_audio(root / row.path, target_sample_rate=target_sample_rate)
    endpoint = detect_speech(audio.waveform, audio.sample_rate, endpoint_config)
    if not endpoint.detected:
        raise BT1PipelineError(
            f"endpoint failed for {row.sample_id}: {endpoint.reason}"
        )
    if endpoint.start_sample is None or endpoint.end_sample is None:
        raise BT1PipelineError(f"endpoint returned no boundary for {row.sample_id}")

    stable_start, stable_end = middle_third(endpoint.start_sample, endpoint.end_sample)
    segment = audio.waveform[stable_start:stable_end]
    segment = pre_emphasize(segment, pre_emphasis)
    frames = frame_signal(
        segment,
        audio.sample_rate,
        framing_config or FramingConfig(),
    )
    spectra = extract_fft(frames, n_fft)
    spectra = transform_magnitude(spectra, magnitude_transform)
    spectra = smooth_frequency_bins(spectra, frequency_smoothing_bins)
    vector = mean_frame_spectra(spectra)
    if normalization == "l2":
        vector = l2_normalize(vector)
    elif normalization != "none":
        raise ValueError(f"unsupported normalization: {normalization}")
    return FileFFTVector(
        sample_id=row.sample_id,
        path=row.path,
        split=row.split,
        speaker_id=row.speaker_id,
        label=row.label,
        n_fft=n_fft,
        frame_count=int(frames.shape[0]),
        speech_start=endpoint.start_sample,
        speech_end=endpoint.end_sample,
        stable_start=stable_start,
        stable_end=stable_end,
        vector=vector,
    )


def _endpoint_config(config: Mapping[str, Any]) -> EndpointConfig:
    endpoint = config["endpoint"]
    return EndpointConfig(
        frame_length_ms=float(config["framing"]["frame_length_ms"]),
        hop_length_ms=float(config["framing"]["hop_length_ms"]),
        edge_fraction=float(endpoint["edge_fraction"]),
        noise_multiplier=float(endpoint["noise_multiplier"]),
        relative_floor=float(endpoint["relative_floor"]),
        minimum_speech_ms=float(endpoint["minimum_speech_ms"]),
        maximum_gap_ms=float(endpoint["maximum_gap_ms"]),
        padding_ms=float(endpoint["padding_ms"]),
    )


def _framing_config(config: Mapping[str, Any]) -> FramingConfig:
    framing = config["framing"]
    return FramingConfig(
        frame_length_ms=float(framing["frame_length_ms"]),
        hop_length_ms=float(framing["hop_length_ms"]),
        window=str(framing["window"]),
        center=bool(framing["center"]),
        pad_end=bool(framing["pad_end"]),
    )


def _write_csv(path: Path, rows: Sequence[object | Mapping[str, object]]) -> Path:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    dictionaries: list[dict[str, object]] = []
    for row in rows:
        dictionaries.append(
            asdict(row) if hasattr(row, "__dataclass_fields__") else dict(row)
        )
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


def _feature_metadata(feature: FileFFTVector) -> dict[str, object]:
    return {
        "sample_id": feature.sample_id,
        "path": feature.path,
        "split": feature.split,
        "speaker_id": feature.speaker_id,
        "label": feature.label,
        "n_fft": feature.n_fft,
        "frame_count": feature.frame_count,
        "speech_start": feature.speech_start,
        "speech_end": feature.speech_end,
        "stable_start": feature.stable_start,
        "stable_end": feature.stable_end,
    }


def _extract_rows(
    project_root: Path,
    rows: Sequence[ManifestRow],
    n_fft: int,
    config: Mapping[str, Any],
) -> tuple[list[FileFFTVector], list[FailureRow]]:
    target_rate = int(config["audio"]["target_sample_rate"])
    endpoint_config = _endpoint_config(config)
    framing_config = _framing_config(config)
    pre_emphasis = float(config["features"].get("pre_emphasis", 0.0))
    magnitude_transform = str(config["features"].get("magnitude_transform", "linear"))
    smoothing_bins = int(config["features"].get("frequency_smoothing_bins", 1))
    normalization = str(config["features"]["normalization"])
    features: list[FileFFTVector] = []
    failures: list[FailureRow] = []
    for row in rows:
        try:
            features.append(
                extract_file_vector(
                    project_root,
                    row,
                    n_fft,
                    target_sample_rate=target_rate,
                    endpoint_config=endpoint_config,
                    framing_config=framing_config,
                    pre_emphasis=pre_emphasis,
                    magnitude_transform=magnitude_transform,
                    frequency_smoothing_bins=smoothing_bins,
                    normalization=normalization,
                )
            )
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


def _write_prototypes(
    output_dir: Path,
    prototypes: np.ndarray,
    labels: Sequence[str],
    sample_rate: int,
) -> None:
    np.save(output_dir / "prototypes.npy", prototypes)
    rows = []
    for label, vector in zip(labels, prototypes):
        row: dict[str, object] = {"label": label}
        row.update(
            {f"bin_{index}": float(value) for index, value in enumerate(vector)}
        )
        rows.append(row)
    _write_csv(output_dir / "prototypes.csv", rows)

    n_fft = int(prototypes.shape[1])
    frequencies = np.arange(n_fft, dtype=np.float64) * sample_rate / n_fft
    figure, axis = plt.subplots(figsize=(11, 5))
    for label, vector in zip(labels, prototypes):
        axis.plot(frequencies, vector, linewidth=0.9, label=f"/{label}/")
    axis.set_xlabel("Frequency bin mapped to Hz (full FFT)")
    axis.set_ylabel("Mean magnitude")
    axis.set_title(f"BT1 vowel prototypes - N_FFT={n_fft}")
    axis.legend(ncol=len(labels))
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "prototypes.png", dpi=180)
    plt.close(figure)


def _write_confusion_csv(
    path: Path, matrix: np.ndarray, labels: Sequence[str]
) -> Path:
    rows = []
    for label, values in zip(labels, matrix):
        row: dict[str, object] = {"true_label": label}
        row.update(
            {
                f"predicted_{predicted}": int(value)
                for predicted, value in zip(labels, values)
            }
        )
        rows.append(row)
    return _write_csv(path, rows)


def _per_label_metrics(
    predictions: Sequence[BT1PredictionRow],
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


def _run_fft(
    project_root: Path,
    rows: Sequence[ManifestRow],
    config: Mapping[str, Any],
    n_fft: int,
    output_dir: Path,
) -> FFTResult:
    output_dir.mkdir(parents=True, exist_ok=False)
    labels = tuple(config["evaluation"]["label_order"])
    if labels != LABELS:
        raise BT1PipelineError(f"BT1 label order must be {LABELS}, got {labels}")
    train_rows = [row for row in rows if row.split == "train"]
    test_rows = [row for row in rows if row.split == "test"]
    expected_train = int(
        config["data"]["vowels"]["expected_files_by_split"]["train"]
    )
    expected_test = int(
        config["data"]["vowels"]["expected_files_by_split"]["test"]
    )
    if len(train_rows) != expected_train or len(test_rows) != expected_test:
        raise BT1PipelineError(
            f"manifest count mismatch: train={len(train_rows)}, test={len(test_rows)}"
        )

    train_features, train_failures = _extract_rows(
        project_root, train_rows, n_fft, config
    )
    if train_features:
        _write_csv(
            output_dir / "train_features.csv",
            [_feature_metadata(feature) for feature in train_features],
        )
    if train_failures:
        _write_csv(output_dir / "train_failures.csv", train_failures)
        raise BT1PipelineError(
            f"N_FFT={n_fft}: {len(train_failures)} train files failed; "
            "prototype training aborted"
        )

    vectors_by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    for feature in train_features:
        vectors_by_label[feature.label].append(feature.vector)
    expected_per_label = expected_train // len(labels)
    prototypes = fit_prototypes(
        vectors_by_label,
        labels,
        expected_per_label=expected_per_label,
        normalization=str(config["features"]["normalization"]),
    )
    sample_rate = int(config["audio"]["target_sample_rate"])
    _write_prototypes(output_dir, prototypes, labels, sample_rate)

    endpoint_config = _endpoint_config(config)
    framing_config = _framing_config(config)
    predictions: list[BT1PredictionRow] = []
    for row in test_rows:
        try:
            feature = extract_file_vector(
                project_root,
                row,
                n_fft,
                target_sample_rate=sample_rate,
                endpoint_config=endpoint_config,
                framing_config=framing_config,
                pre_emphasis=float(config["features"].get("pre_emphasis", 0.0)),
                magnitude_transform=str(
                    config["features"].get("magnitude_transform", "linear")
                ),
                frequency_smoothing_bins=int(
                    config["features"].get("frequency_smoothing_bins", 1)
                ),
                normalization=str(config["features"]["normalization"]),
            )
            predicted, distances = predict_vector(feature.vector, prototypes, labels)
            predictions.append(
                BT1PredictionRow(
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
                BT1PredictionRow(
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
                    frame_count=None,
                    speech_start=None,
                    speech_end=None,
                    stable_start=None,
                    stable_end=None,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    if len(predictions) != expected_test:
        raise BT1PipelineError(
            f"N_FFT={n_fft}: produced {len(predictions)} predictions; "
            f"expected {expected_test}"
        )
    _write_csv(output_dir / "predictions.csv", predictions)
    metrics = evaluate_predictions(
        [prediction.metric_record() for prediction in predictions], labels
    )
    metrics_payload = metrics.to_dict()
    metrics_payload.update(
        {
            "task": TASK_ID,
            "n_fft": n_fft,
            "n_train_expected": expected_train,
            "n_train_success": len(train_features),
            "n_train_failed": len(train_failures),
        }
    )
    _write_json(output_dir / "metrics.json", metrics_payload)
    _write_confusion_csv(
        output_dir / "confusion_matrix.csv", metrics.confusion_matrix, labels
    )
    plot_confusion_matrix(
        metrics.confusion_matrix,
        labels,
        output_dir / "confusion_matrix.png",
        title=f"BT1 confusion matrix - N_FFT={n_fft}",
    )
    per_label = _per_label_metrics(predictions, metrics)
    _write_csv(output_dir / "per_label_metrics.csv", per_label)

    train_frames = [feature.frame_count for feature in train_features]
    test_frames = [
        prediction.frame_count
        for prediction in predictions
        if prediction.frame_count is not None
    ]
    return FFTResult(
        n_fft=n_fft,
        metrics=metrics,
        output_dir=output_dir,
        train_frame_min=min(train_frames),
        train_frame_max=max(train_frames),
        test_frame_min=min(test_frames) if test_frames else None,
        test_frame_max=max(test_frames) if test_frames else None,
        per_label_rows=per_label,
    )


def _plot_accuracy(results: Sequence[FFTResult], output_path: Path) -> None:
    n_ffts = [result.n_fft for result in results]
    accuracies = [result.metrics.accuracy for result in results]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    bars = axis.bar([str(value) for value in n_ffts], accuracies, color="tab:blue")
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("N_FFT")
    axis.set_ylabel("Accuracy")
    axis.set_title("BT1 accuracy by FFT size")
    for bar, accuracy in zip(bars, accuracies):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            min(0.98, accuracy + 0.02),
            f"{accuracy:.2%}",
            ha="center",
        )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _run_summary(
    run_dir: Path,
    results: Sequence[FFTResult],
    best: FFTResult,
    dataset_summary: Mapping[str, object],
    pre_emphasis: float,
    magnitude_transform: str,
    frequency_smoothing_bins: int,
    normalization: str,
) -> None:
    lines = [
        "# BT1 baseline run",
        "",
        "- Status: PASS",
        f"- Dataset: train={dataset_summary['train']}, test={dataset_summary['test']}",
        f"- Pre-emphasis: {pre_emphasis}",
        f"- Magnitude transform: {magnitude_transform}",
        f"- Frequency smoothing bins: {frequency_smoothing_bins}",
        f"- Vector normalization: {normalization}",
        "- Failed-file policy: failed test files count as incorrect",
        "- Model selection note: best N_FFT is reported only because the exam explicitly requires comparison of all three required FFT sizes.",
        "",
        "## Accuracy",
        "",
        "| N_FFT | Correct | Success | Failed | Expected | Accuracy |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = result.metrics
        lines.append(
            f"| {result.n_fft} | {metrics.n_correct} | {metrics.n_success} | "
            f"{metrics.n_failed} | {metrics.n_expected} | {metrics.accuracy:.6f} |"
        )
    lines.extend(
        [
            "",
            f"## Best required configuration: N_FFT={best.n_fft}",
            "",
            "| Label | Correct | Expected | Failed | Accuracy | Most confused with | Count |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in best.per_label_rows:
        lines.append(
            f"| /{row['label']}/ | {row['n_correct']} | {row['n_expected']} | "
            f"{row['n_failed']} | {float(row['accuracy']):.6f} | "
            f"{row['most_confused_with']} | {row['most_confused_count']} |"
        )
    lines.extend(
        [
            "",
            "The confusion matrix counts successful predictions only; failed files remain in the accuracy denominator and are listed in predictions.csv.",
        ]
    )
    (run_dir / "RUN_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run_bt1(
    project_root: str | Path,
    config_path: str | Path = "assignments/bt1/config.yaml",
    *,
    output_root: str | Path = "assignments/bt1/results",
    run_id: str | None = None,
    n_ffts: Sequence[int] | None = None,
    pre_emphasis: float | None = None,
    magnitude_transform: str | None = None,
    frequency_smoothing_bins: int | None = None,
    normalization: str | None = None,
) -> Path:
    """Run the complete required BT1 baseline and export reproducible artifacts."""

    root = Path(project_root).resolve()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config = deepcopy(load_config(config_file, project_root=root))
    selected_pre_emphasis = (
        float(config["features"].get("pre_emphasis", 0.0))
        if pre_emphasis is None
        else float(pre_emphasis)
    )
    if not 0.0 <= selected_pre_emphasis < 1.0:
        raise BT1PipelineError("pre_emphasis must satisfy 0 <= value < 1")
    config["features"]["pre_emphasis"] = selected_pre_emphasis
    selected_transform = magnitude_transform or str(
        config["features"].get("magnitude_transform", "linear")
    )
    if selected_transform not in {"linear", "log1p"}:
        raise BT1PipelineError(
            "magnitude_transform must be 'linear' or 'log1p', "
            f"got {selected_transform!r}"
        )
    config["features"]["magnitude_transform"] = selected_transform
    selected_smoothing_bins = (
        int(config["features"].get("frequency_smoothing_bins", 1))
        if frequency_smoothing_bins is None
        else int(frequency_smoothing_bins)
    )
    if selected_smoothing_bins < 1 or selected_smoothing_bins % 2 == 0:
        raise BT1PipelineError(
            "frequency_smoothing_bins must be a positive odd integer"
        )
    config["features"]["frequency_smoothing_bins"] = selected_smoothing_bins
    selected_normalization = normalization or str(config["features"]["normalization"])
    if selected_normalization not in {"none", "l2"}:
        raise BT1PipelineError(
            f"normalization must be 'none' or 'l2', got {selected_normalization!r}"
        )
    config["features"]["normalization"] = selected_normalization
    configured_n_ffts = tuple(int(value) for value in config["features"]["n_fft"])
    selected_n_ffts = tuple(int(value) for value in (n_ffts or configured_n_ffts))
    if not selected_n_ffts or len(selected_n_ffts) != len(set(selected_n_ffts)):
        raise BT1PipelineError("n_fft values must be non-empty and unique")
    unsupported = set(selected_n_ffts) - set(configured_n_ffts)
    if unsupported:
        raise BT1PipelineError(f"n_fft values not allowed by config: {sorted(unsupported)}")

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

    run_config = dict(config)
    run_config["run"] = {
        "run_id": resolved_run_id,
        "selected_n_fft": list(selected_n_ffts),
        "failed_test_policy": "failed files count as incorrect",
        "pre_emphasis": selected_pre_emphasis,
        "magnitude_transform": selected_transform,
        "frequency_smoothing_bins": selected_smoothing_bins,
        "normalization": selected_normalization,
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

    log(f"BT1 run_id={resolved_run_id}")
    log(f"pre_emphasis={selected_pre_emphasis}")
    log(f"magnitude_transform={selected_transform}")
    log(f"frequency_smoothing_bins={selected_smoothing_bins}")
    log(f"normalization={selected_normalization}")
    log(f"dataset train={dataset_summary['train']} test={dataset_summary['test']}")
    results: list[FFTResult] = []
    try:
        for n_fft in selected_n_ffts:
            log(f"start N_FFT={n_fft}")
            result = _run_fft(
                root,
                rows,
                config,
                n_fft,
                run_dir / f"fft_{n_fft}",
            )
            results.append(result)
            log(
                f"finish N_FFT={n_fft}: correct={result.metrics.n_correct}/"
                f"{result.metrics.n_expected}, accuracy={result.metrics.accuracy:.6f}, "
                f"failed={result.metrics.n_failed}"
            )
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise

    accuracy_rows = [
        {
            "n_fft": result.n_fft,
            "n_correct": result.metrics.n_correct,
            "n_success": result.metrics.n_success,
            "n_failed": result.metrics.n_failed,
            "n_expected": result.metrics.n_expected,
            "accuracy": result.metrics.accuracy,
            "train_frame_min": result.train_frame_min,
            "train_frame_max": result.train_frame_max,
            "test_frame_min": result.test_frame_min,
            "test_frame_max": result.test_frame_max,
        }
        for result in results
    ]
    _write_csv(run_dir / "accuracy_by_fft.csv", accuracy_rows)
    _plot_accuracy(results, run_dir / "accuracy_by_fft.png")
    best = max(results, key=lambda result: (result.metrics.accuracy, -result.n_fft))
    shutil.copyfile(
        best.output_dir / "confusion_matrix.csv",
        run_dir / "best_confusion_matrix.csv",
    )
    shutil.copyfile(
        best.output_dir / "confusion_matrix.png",
        run_dir / "best_confusion_matrix.png",
    )
    _write_json(
        run_dir / "summary.json",
        {
            "task": TASK_ID,
            "run_id": resolved_run_id,
            "status": "PASS",
            "best_n_fft": best.n_fft,
            "best_accuracy": best.metrics.accuracy,
            "pre_emphasis": selected_pre_emphasis,
            "magnitude_transform": selected_transform,
            "frequency_smoothing_bins": selected_smoothing_bins,
            "normalization": selected_normalization,
            "results": accuracy_rows,
        },
    )
    _run_summary(
        run_dir,
        results,
        best,
        dataset_summary,
        selected_pre_emphasis,
        selected_transform,
        selected_smoothing_bins,
        selected_normalization,
    )
    log(f"PASS: best N_FFT={best.n_fft}, accuracy={best.metrics.accuracy:.6f}")
    return run_dir

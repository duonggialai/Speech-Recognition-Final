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
STATUS = "baseline_k1_implemented"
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
    predictions: Sequence[BT2PredictionRow],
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


def run_bt2(
    project_root: str | Path,
    config_path: str | Path = "assignments/bt2/config.yaml",
    *,
    output_root: str | Path = "results/bt2",
    run_id: str | None = None,
) -> Path:
    """Run the basic BT2 MFCC mean-prototype baseline only."""

    root = Path(project_root).resolve()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    config = deepcopy(load_config(config_file, project_root=root))
    if int(config["features"]["n_mfcc"]) != 13:
        raise BT2PipelineError("BT2 baseline requires exactly 13 MFCC coefficients")

    output_base = Path(output_root)
    if not output_base.is_absolute():
        output_base = root / output_base
    resolved_run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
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
        "stage": "basic BT2 baseline only",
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

    log(f"BT2 basic baseline run_id={resolved_run_id}")
    log("stage=basic MFCC mean-prototype baseline; advanced K-means not started")
    log(f"seed={config['project']['seed']}")
    log(f"dataset train={dataset_summary['train']} test={dataset_summary['test']}")
    try:
        metrics = _run_baseline(
            root,
            rows,
            config,
            run_dir / "baseline_k1",
        )
        log(
            f"finish baseline: correct={metrics.n_correct}/{metrics.n_expected}, "
            f"accuracy={metrics.accuracy:.6f}, failed={metrics.n_failed}"
        )
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise

    summary = {
        "task": TASK_ID,
        "run_id": resolved_run_id,
        "stage": "basic BT2 baseline only",
        "status": "PASS",
        "n_mfcc": 13,
        "advanced_kmeans_status": "not_started",
        **metrics.to_dict(),
    }
    _write_json(run_dir / "summary.json", summary)
    lines = [
        "# BT2 basic baseline: MFCC mean prototypes",
        "",
        "- Status: PASS",
        "- Advanced K-means K=2,3,4,5: not started",
        f"- Dataset: train={dataset_summary['train']}, test={dataset_summary['test']}",
        "- Feature: 13 MFCC coefficients including C0",
        "- Training: equal-weight mean over frames, then equal-weight mean over 28 files per vowel",
        "- Test decision: minimum Euclidean distance to five mean prototypes",
        "- Failed-file policy: failed test files count as incorrect",
        f"- Result: {metrics.n_correct}/{metrics.n_expected} = {metrics.accuracy:.6f}",
    ]
    (run_dir / "RUN_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    log(
        f"PASS: baseline accuracy={metrics.accuracy:.6f}, "
        f"failed={metrics.n_failed}"
    )
    return run_dir


def run_bt2_baseline(
    project_root: str | Path,
    config_path: str | Path = "assignments/bt2/config.yaml",
    *,
    output_root: str | Path = "results/bt2",
    run_id: str | None = None,
) -> Path:
    """Alias for the basic BT2 baseline run."""

    return run_bt2(
        project_root,
        config_path,
        output_root=output_root,
        run_id=run_id,
    )

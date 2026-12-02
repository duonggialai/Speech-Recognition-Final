"""Evaluation with an explicit failed-file policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PredictionRecord:
    sample_id: str
    speaker_id: str
    true_label: str
    predicted_label: str | None
    status: str = "ok"
    error: str = ""


@dataclass(frozen=True)
class MetricsBundle:
    labels: tuple[str, ...]
    confusion_matrix: np.ndarray
    n_expected: int
    n_success: int
    n_failed: int
    n_correct: int
    accuracy: float
    failed_policy: str = "failed files count as incorrect"

    def to_dict(self) -> dict[str, object]:
        return {
            "labels": list(self.labels),
            "confusion_matrix": self.confusion_matrix.tolist(),
            "n_expected": self.n_expected,
            "n_success": self.n_success,
            "n_failed": self.n_failed,
            "n_correct": self.n_correct,
            "accuracy": self.accuracy,
            "failed_policy": self.failed_policy,
        }


def evaluate_predictions(
    records: Sequence[PredictionRecord], labels: Sequence[str]
) -> MetricsBundle:
    label_tuple = tuple(labels)
    if len(label_tuple) != len(set(label_tuple)):
        raise ValueError("labels must be unique")
    index = {label: position for position, label in enumerate(label_tuple)}
    matrix = np.zeros((len(label_tuple), len(label_tuple)), dtype=np.int64)
    success = 0
    correct = 0
    for record in records:
        if record.true_label not in index:
            raise ValueError(f"unknown true label: {record.true_label}")
        if record.status != "ok" or record.predicted_label not in index:
            continue
        success += 1
        matrix[index[record.true_label], index[record.predicted_label]] += 1
        correct += int(record.true_label == record.predicted_label)

    expected = len(records)
    failed = expected - success
    accuracy = correct / expected if expected else 0.0
    return MetricsBundle(
        labels=label_tuple,
        confusion_matrix=matrix,
        n_expected=expected,
        n_success=success,
        n_failed=failed,
        n_correct=correct,
        accuracy=accuracy,
    )

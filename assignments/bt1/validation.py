"""Speaker-grouped validation for controlled BT1 feature experiments."""

from __future__ import annotations

import argparse
import shutil
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml

from pipeline import (
    LABELS,
    BT1PipelineError,
    _extract_rows,
    _write_csv,
    _write_json,
    fit_prototypes,
    predict_vector,
)
from speechlab.config import load_config
from speechlab.data.manifest import load_vowel_manifest
from speechlab.data.splits import make_group_folds
from speechlab.evaluation.exports import export_environment, export_manifest
from speechlab.evaluation.metrics import PredictionRecord, evaluate_predictions


@dataclass(frozen=True)
class FoldResult:
    pre_emphasis: float
    magnitude_transform: str
    frequency_smoothing_bins: int
    normalization: str
    n_fft: int
    fold: int
    n_train_speakers: int
    n_validation_speakers: int
    n_train_files: int
    n_validation_files: int
    n_correct: int
    n_failed: int
    accuracy: float
    train_speakers: str
    validation_speakers: str


def compare_normalizations(
    project_root: str | Path,
    *,
    config_path: str | Path = "assignments/bt1/config.yaml",
    output_root: str | Path = "assignments/bt1/results",
    run_id: str | None = None,
    n_fft: int = 512,
    pre_emphasis: float = 0.0,
    magnitude_transform: str = "linear",
    frequency_smoothing_bins: int = 1,
    normalizations: Sequence[str] = ("none", "l2"),
) -> Path:
    root = Path(project_root).resolve()
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    base_config = load_config(config_file, project_root=root)
    allowed = {"none", "l2"}
    if not normalizations or set(normalizations) - allowed:
        raise BT1PipelineError(
            f"normalizations must be a non-empty subset of {sorted(allowed)}"
        )
    if magnitude_transform not in {"linear", "log1p"}:
        raise BT1PipelineError(
            "magnitude_transform must be 'linear' or 'log1p'"
        )
    if not 0.0 <= pre_emphasis < 1.0:
        raise BT1PipelineError("pre_emphasis must satisfy 0 <= value < 1")
    if frequency_smoothing_bins < 1 or frequency_smoothing_bins % 2 == 0:
        raise BT1PipelineError(
            "frequency_smoothing_bins must be a positive odd integer"
        )
    if n_fft not in {int(value) for value in base_config["features"]["n_fft"]}:
        raise BT1PipelineError(f"N_FFT={n_fft} is not allowed by BT1 config")

    vowels = base_config["data"]["vowels"]
    rows = load_vowel_manifest(
        root,
        vowels["split_manifest"],
        expected_files_by_split=vowels["expected_files_by_split"],
        expected_speakers_by_split=vowels["expected_speakers_by_split"],
        compute_hash=False,
    )
    train_rows = [row for row in rows if row.split == "train"]
    validation_config = base_config["validation"]
    folds = make_group_folds(
        train_rows,
        n_splits=int(validation_config["n_splits"]),
        seed=int(validation_config["seed"]),
        shuffle=bool(validation_config["shuffle_groups"]),
    )

    output_base = Path(output_root)
    if not output_base.is_absolute():
        output_base = root / output_base
    resolved_run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = output_base / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    run_config = deepcopy(base_config)
    run_config["features"]["pre_emphasis"] = pre_emphasis
    run_config["features"]["magnitude_transform"] = magnitude_transform
    run_config["features"]["frequency_smoothing_bins"] = frequency_smoothing_bins
    run_config["run"] = {
        "run_id": resolved_run_id,
        "n_fft": n_fft,
        "pre_emphasis": pre_emphasis,
        "frequency_smoothing_bins": frequency_smoothing_bins,
        "normalizations": list(normalizations),
        "selection_data": "train-only GroupKFold by speaker_id",
        "validation_seed": int(validation_config["seed"]),
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(run_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    export_environment(run_dir / "environment.json")
    export_manifest(run_dir / "dataset_manifest.csv", rows)
    shutil.copyfile(root / vowels["split_manifest"], run_dir / "split_manifest.csv")
    log_lines = [
        f"run_id={resolved_run_id}",
        f"pre_emphasis={pre_emphasis}",
        f"magnitude_transform={magnitude_transform}",
        f"frequency_smoothing_bins={frequency_smoothing_bins}",
        f"normalizations={','.join(normalizations)}",
        f"n_fft={n_fft}",
        f"validation_seed={validation_config['seed']}",
    ]

    fold_results: list[FoldResult] = []
    prediction_rows: list[dict[str, object]] = []
    for normalization in normalizations:
        config = deepcopy(base_config)
        config["features"]["pre_emphasis"] = pre_emphasis
        config["features"]["magnitude_transform"] = magnitude_transform
        config["features"]["frequency_smoothing_bins"] = frequency_smoothing_bins
        config["features"]["normalization"] = normalization
        features, failures = _extract_rows(root, train_rows, n_fft, config)
        if failures:
            _write_csv(run_dir / f"failures_{normalization}.csv", failures)
            raise BT1PipelineError(
                f"normalization={normalization}: {len(failures)} train files failed"
            )
        features_by_id = {feature.sample_id: feature for feature in features}

        for fold in folds:
            fold_train_rows = [train_rows[int(index)] for index in fold.train_indices]
            fold_validation_rows = [
                train_rows[int(index)] for index in fold.validation_indices
            ]
            vectors_by_label: dict[str, list[np.ndarray]] = {
                label: [] for label in LABELS
            }
            for row in fold_train_rows:
                vectors_by_label[row.label].append(features_by_id[row.sample_id].vector)
            prototypes = fit_prototypes(
                vectors_by_label,
                LABELS,
                expected_per_label=len(fold.train_speakers),
                normalization=normalization,
            )

            predictions: list[PredictionRecord] = []
            for row in fold_validation_rows:
                feature = features_by_id[row.sample_id]
                predicted, _ = predict_vector(feature.vector, prototypes, LABELS)
                predictions.append(
                    PredictionRecord(
                        sample_id=row.sample_id,
                        speaker_id=row.speaker_id,
                        true_label=row.label,
                        predicted_label=predicted,
                    )
                )
                prediction_rows.append(
                    {
                        "pre_emphasis": pre_emphasis,
                        "magnitude_transform": magnitude_transform,
                        "frequency_smoothing_bins": frequency_smoothing_bins,
                        "normalization": normalization,
                        "n_fft": n_fft,
                        "fold": fold.fold,
                        "sample_id": row.sample_id,
                        "speaker_id": row.speaker_id,
                        "true_label": row.label,
                        "predicted_label": predicted,
                        "correct": predicted == row.label,
                        "status": "ok",
                        "error": "",
                    }
                )
            metrics = evaluate_predictions(predictions, LABELS)
            fold_results.append(
                FoldResult(
                    pre_emphasis=pre_emphasis,
                    magnitude_transform=magnitude_transform,
                    frequency_smoothing_bins=frequency_smoothing_bins,
                    normalization=normalization,
                    n_fft=n_fft,
                    fold=fold.fold,
                    n_train_speakers=len(fold.train_speakers),
                    n_validation_speakers=len(fold.validation_speakers),
                    n_train_files=len(fold_train_rows),
                    n_validation_files=len(fold_validation_rows),
                    n_correct=metrics.n_correct,
                    n_failed=metrics.n_failed,
                    accuracy=metrics.accuracy,
                    train_speakers="|".join(fold.train_speakers),
                    validation_speakers="|".join(fold.validation_speakers),
                )
            )

    _write_csv(run_dir / "fold_results.csv", fold_results)
    _write_csv(run_dir / "predictions.csv", prediction_rows)
    summary_rows: list[dict[str, object]] = []
    for normalization in normalizations:
        values = np.asarray(
            [row.accuracy for row in fold_results if row.normalization == normalization],
            dtype=np.float64,
        )
        summary_rows.append(
            {
                "pre_emphasis": pre_emphasis,
                "magnitude_transform": magnitude_transform,
                "frequency_smoothing_bins": frequency_smoothing_bins,
                "normalization": normalization,
                "n_fft": n_fft,
                "n_folds": int(values.size),
                "mean_accuracy": float(values.mean()),
                "std_accuracy": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "min_accuracy": float(values.min()),
                "max_accuracy": float(values.max()),
            }
        )
    _write_csv(run_dir / "summary.csv", summary_rows)
    best = max(
        summary_rows,
        key=lambda row: (
            float(row["mean_accuracy"]),
            -float(row["std_accuracy"]),
            row["normalization"] == "none",
        ),
    )
    _write_json(
        run_dir / "summary.json",
        {
            "run_id": resolved_run_id,
            "selection_data": "train-only GroupKFold by speaker_id",
            "n_fft": n_fft,
            "pre_emphasis": pre_emphasis,
            "magnitude_transform": magnitude_transform,
            "frequency_smoothing_bins": frequency_smoothing_bins,
            "best_normalization": best["normalization"],
            "results": summary_rows,
        },
    )
    lines = [
        "# BT1 feature validation",
        "",
        "Selection uses only the 28 official train speakers with GroupKFold.",
        "",
        "| Pre-emphasis | Magnitude transform | Smooth bins | Normalization | N_FFT | Mean accuracy | Std | Min | Max |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {float(row['pre_emphasis']):.2f} | "
            f"{row['magnitude_transform']} | "
            f"{row['frequency_smoothing_bins']} | {row['normalization']} | "
            f"{row['n_fft']} | "
            f"{float(row['mean_accuracy']):.6f} | "
            f"{float(row['std_accuracy']):.6f} | "
            f"{float(row['min_accuracy']):.6f} | "
            f"{float(row['max_accuracy']):.6f} |"
        )
    lines.extend(["", f"Selected by validation: `{best['normalization']}`."])
    (run_dir / "RUN_SUMMARY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    log_lines.append(
        f"best_normalization={best['normalization']} "
        f"mean_accuracy={float(best['mean_accuracy']):.6f}"
    )
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "run.log").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    print((run_dir / "RUN_SUMMARY.md").read_text(encoding="utf-8"))
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="assignments/bt1/config.yaml")
    parser.add_argument("--output-root", default="assignments/bt1/results")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--n-fft", type=int, choices=(512, 1024, 2048), default=512)
    parser.add_argument("--pre-emphasis", type=float, default=0.0)
    parser.add_argument("--frequency-smoothing-bins", type=int, default=1)
    parser.add_argument(
        "--magnitude-transform",
        choices=("linear", "log1p"),
        default="linear",
    )
    parser.add_argument(
        "--normalization",
        action="append",
        choices=("none", "l2"),
        help="repeat to compare selected modes; default compares none and l2",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        output = compare_normalizations(
            args.project_root,
            config_path=args.config,
            output_root=args.output_root,
            run_id=args.run_id,
            n_fft=args.n_fft,
            pre_emphasis=args.pre_emphasis,
            magnitude_transform=args.magnitude_transform,
            frequency_smoothing_bins=args.frequency_smoothing_bins,
            normalizations=args.normalization or ("none", "l2"),
        )
    except (BT1PipelineError, FileExistsError, ValueError) as exc:
        print(f"BT1 validation failed: {type(exc).__name__}: {exc}")
        return 2
    print(f"BT1 validation completed: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

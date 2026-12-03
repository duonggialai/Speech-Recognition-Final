"""Build and validate the canonical vowel manifest."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd
import soundfile as sf

from .labels import VOWEL_LABELS, validate_vowel_label


class ManifestValidationError(ValueError):
    """Raised when the configured dataset contract is violated."""


@dataclass(frozen=True)
class ManifestRow:
    sample_id: str
    path: str
    dataset: str
    split: str
    speaker_id: str
    label: str
    source_folder: str
    sample_rate: int | None
    channels: int | None
    sample_width: str | None
    frames: int | None
    duration_sec: float | None
    status: str
    reason: str
    sha256: str | None


REQUIRED_COLUMNS = {
    "sample_id",
    "path",
    "official_split",
    "speaker_id",
    "label",
    "source_folder",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_vowel_manifest(
    project_root: str | Path,
    split_manifest: str | Path = "configs/vowel_split.csv",
    *,
    expected_files_by_split: Mapping[str, int] | None = None,
    expected_speakers_by_split: Mapping[str, int] | None = None,
    compute_hash: bool = True,
    strict: bool = True,
) -> list[ManifestRow]:
    """Load the official split and enrich it with measured WAV metadata."""

    root = Path(project_root).resolve()
    manifest_path = Path(split_manifest)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    if not manifest_path.is_file():
        raise ManifestValidationError(f"split manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames or ())
        if missing_columns:
            raise ManifestValidationError(
                f"split manifest missing columns: {sorted(missing_columns)}"
            )
        source_rows = list(reader)

    rows: list[ManifestRow] = []
    for source in source_rows:
        relative_path = Path(source["path"])
        absolute_path = root / relative_path
        split = source["official_split"].strip().lower()
        speaker_id = source["speaker_id"].strip()
        reason = ""
        status = "ok"
        sample_rate: int | None = None
        channels: int | None = None
        sample_width: str | None = None
        frames: int | None = None
        duration: float | None = None
        checksum: str | None = None

        try:
            label = validate_vowel_label(source["label"])
            if split not in {"train", "test"}:
                raise ManifestValidationError(f"invalid split: {split!r}")
            if absolute_path.stem.lower() != label:
                raise ManifestValidationError("label does not match file stem")
            if absolute_path.parent.name != speaker_id:
                raise ManifestValidationError("speaker_id does not match parent folder")
            info = sf.info(absolute_path)
            sample_rate = int(info.samplerate)
            channels = int(info.channels)
            sample_width = info.subtype
            frames = int(info.frames)
            duration = float(info.duration)
            checksum = _sha256(absolute_path) if compute_hash else None
        except Exception as exc:  # Preserve every row and its failure reason.
            label = source["label"].strip().lower()
            status = "error"
            reason = f"{type(exc).__name__}: {exc}"

        rows.append(
            ManifestRow(
                sample_id=source["sample_id"].strip(),
                path=relative_path.as_posix(),
                dataset="vowels",
                split=split,
                speaker_id=speaker_id,
                label=label,
                source_folder=source["source_folder"].strip(),
                sample_rate=sample_rate,
                channels=channels,
                sample_width=sample_width,
                frames=frames,
                duration_sec=duration,
                status=status,
                reason=reason,
                sha256=checksum,
            )
        )

    validate_vowel_manifest(
        rows,
        expected_files_by_split=expected_files_by_split,
        expected_speakers_by_split=expected_speakers_by_split,
        strict=strict,
    )
    return rows


def validate_vowel_manifest(
    rows: Sequence[ManifestRow],
    *,
    expected_files_by_split: Mapping[str, int] | None = None,
    expected_speakers_by_split: Mapping[str, int] | None = None,
    strict: bool = True,
) -> None:
    expected_files = dict(expected_files_by_split or {"train": 140, "test": 70})
    expected_speakers = dict(
        expected_speakers_by_split or {"train": 28, "test": 14}
    )
    if set(expected_files) != {"train", "test"}:
        raise ManifestValidationError(
            "expected_files_by_split must contain exactly train and test"
        )
    if set(expected_speakers) != {"train", "test"}:
        raise ManifestValidationError(
            "expected_speakers_by_split must contain exactly train and test"
        )

    errors: list[str] = []
    sample_ids = [row.sample_id for row in rows]
    paths = [row.path for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        errors.append("duplicate sample_id")
    if len(paths) != len(set(paths)):
        errors.append("duplicate path")

    failed = [row for row in rows if row.status != "ok"]
    if failed:
        errors.append(f"{len(failed)} unreadable or invalid rows")

    speakers_by_split: dict[str, set[str]] = {}
    for split in ("train", "test"):
        subset = [row for row in rows if row.split == split]
        speakers = {row.speaker_id for row in subset}
        speakers_by_split[split] = speakers
        expected_split_files = int(expected_files[split])
        expected_split_speakers = int(expected_speakers[split])
        if len(subset) != expected_split_files:
            errors.append(
                f"{split} has {len(subset)} files; expected {expected_split_files}"
            )
        if len(speakers) != expected_split_speakers:
            errors.append(
                f"{split} has {len(speakers)} speakers; "
                f"expected {expected_split_speakers}"
            )
        counts = Counter(row.label for row in subset)
        if expected_split_files % len(VOWEL_LABELS):
            errors.append(
                f"{split} expected file count is not divisible by label count"
            )
        expected_per_label = expected_split_files // len(VOWEL_LABELS)
        if counts != Counter({label: expected_per_label for label in VOWEL_LABELS}):
            errors.append(f"{split} label counts are invalid: {dict(counts)}")

    overlap = speakers_by_split.get("train", set()) & speakers_by_split.get(
        "test", set()
    )
    if overlap:
        errors.append(f"speaker leakage across official split: {sorted(overlap)}")

    hashes = [row.sha256 for row in rows if row.sha256]
    if len(hashes) != len(set(hashes)):
        errors.append("duplicate audio hash")

    if strict and errors:
        raise ManifestValidationError("; ".join(errors))


def manifest_frame(rows: Iterable[ManifestRow]) -> pd.DataFrame:
    return pd.DataFrame(asdict(row) for row in rows)


def manifest_summary(rows: Sequence[ManifestRow]) -> dict[str, object]:
    summary: dict[str, object] = {"total": len(rows)}
    for split in ("train", "test"):
        subset = [row for row in rows if row.split == split]
        summary[split] = {
            "files": len(subset),
            "speakers": len({row.speaker_id for row in subset}),
            "labels": dict(sorted(Counter(row.label for row in subset).items())),
            "failed": sum(row.status != "ok" for row in subset),
        }
    return summary

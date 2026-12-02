"""Read-only audit for the vowel dataset used by BT1-BT3.

This utility uses only the Python standard library. It never writes to the
dataset. JSON is printed to stdout so the caller can archive it if needed.
"""

from __future__ import annotations

import argparse
import array
import collections
import hashlib
import json
import statistics
import sys
import wave
from pathlib import Path
from typing import Any


EXPECTED_LABELS = ["a", "e", "i", "o", "u"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_wav(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()
        compression = wav.getcomptype()
        payload = wav.readframes(frame_count)

    peak: int | None = None
    clipped_samples: int | None = None
    if sample_width == 2:
        samples = array.array("h")
        samples.frombytes(payload)
        peak = max((abs(value) for value in samples), default=0)
        clipped_samples = sum(abs(value) >= 32767 for value in samples)

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "frame_count": frame_count,
        "duration_sec": frame_count / sample_rate if sample_rate else None,
        "compression": compression,
        "peak_pcm": peak,
        "clipped_samples": clipped_samples,
        "sha256": sha256(path),
    }


def audit(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"root": str(root.resolve()), "splits": {}}
    read_errors: list[dict[str, str]] = []
    hashes: dict[str, list[str]] = collections.defaultdict(list)
    speaker_sets: dict[str, set[str]] = {}

    for split in sorted(path for path in root.iterdir() if path.is_dir()):
        rows: list[dict[str, Any]] = []
        non_wav_files = [
            str(path.relative_to(root))
            for path in split.rglob("*")
            if path.is_file() and path.suffix.lower() != ".wav"
        ]

        wav_paths = sorted(
            path
            for path in split.rglob("*")
            if path.is_file() and path.suffix.lower() == ".wav"
        )
        for path in wav_paths:
            try:
                metadata = read_wav(path)
                metadata.update(
                    {
                        "path": str(path.relative_to(root)),
                        "speaker_id": path.parent.name,
                        "label": path.stem.lower(),
                    }
                )
                rows.append(metadata)
                hashes[metadata["sha256"]].append(metadata["path"])
            except (OSError, EOFError, wave.Error) as exc:
                read_errors.append({"path": str(path), "error": repr(exc)})

        speakers = sorted({row["speaker_id"] for row in rows})
        speaker_sets[split.name] = set(speakers)
        bad_label_sets = {
            speaker: sorted(
                row["label"] for row in rows if row["speaker_id"] == speaker
            )
            for speaker in speakers
            if sorted(row["label"] for row in rows if row["speaker_id"] == speaker)
            != EXPECTED_LABELS
        }
        durations = [row["duration_sec"] for row in rows]

        result["splits"][split.name] = {
            "speaker_count": len(speakers),
            "speaker_ids": speakers,
            "file_count": len(rows),
            "label_counts": dict(
                sorted(collections.Counter(row["label"] for row in rows).items())
            ),
            "sample_rates": dict(
                collections.Counter(row["sample_rate"] for row in rows)
            ),
            "channels": dict(collections.Counter(row["channels"] for row in rows)),
            "sample_width_bytes": dict(
                collections.Counter(row["sample_width_bytes"] for row in rows)
            ),
            "compressions": dict(
                collections.Counter(row["compression"] for row in rows)
            ),
            "duration_sec": {
                "min": min(durations) if durations else None,
                "median": statistics.median(durations) if durations else None,
                "mean": statistics.mean(durations) if durations else None,
                "max": max(durations) if durations else None,
            },
            "bad_speaker_label_sets": bad_label_sets,
            "non_wav_files": non_wav_files,
            "silent_files": [
                row["path"] for row in rows if row["peak_pcm"] == 0
            ],
            "files_with_clipping": [
                row["path"]
                for row in rows
                if (row["clipped_samples"] or 0) > 0
            ],
        }

    split_names = sorted(speaker_sets)
    speaker_overlap: list[str] = []
    if len(split_names) == 2:
        speaker_overlap = sorted(
            speaker_sets[split_names[0]] & speaker_sets[split_names[1]]
        )

    result["speaker_overlap"] = speaker_overlap
    result["duplicate_audio_groups"] = [
        paths for paths in hashes.values() if len(paths) > 1
    ]
    result["read_errors"] = read_errors
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path("Dataset_vowels"),
        help="Dataset root containing the official split directories.",
    )
    args = parser.parse_args()

    if not args.root.is_dir():
        parser.error(f"dataset root does not exist: {args.root}")

    report = audit(args.root)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["read_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())

"""Manifest, raw PCM measurements, quality flags, and integrity checks."""

from __future__ import annotations

import csv
import hashlib
import json
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LABELS = ("a", "e", "i", "o", "u")
SPLIT_DIRS = {"train": "NguyenAmHuanLuyen-16k", "test": "NguyenAmKiemThu-16k"}


def load_manifest(project_root: Path, manifest_path: Path) -> list[dict]:
    """Read the official split and retain malformed/missing entries for audit."""
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return rows


def sha256_file(path: Path) -> str:
    """Hash file bytes without loading the full file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pcm(path: Path) -> tuple[np.ndarray, int, int, str]:
    """Read original PCM samples, retaining all channels and sample rate."""
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
        if width != 2 or wav.getcomptype() != "NONE":
            raise ValueError(f"unsupported PCM format: width={width}, compression={wav.getcomptype()}")
        raw = wav.readframes(frames)
    samples = np.frombuffer(raw, dtype="<i2")
    if samples.size != frames * channels:
        raise ValueError("truncated PCM data")
    return samples.reshape(-1, channels).astype(np.float64) / 32768.0, rate, width, "PCM_16"


def quality(samples: np.ndarray, clipping_level: float) -> dict:
    """Measure unprocessed amplitudes; comparisons are per consecutive channel sample."""
    flat = samples.ravel()
    if flat.size == 0:
        raise ValueError("empty WAV")
    finite = np.isfinite(flat)
    good = flat[finite]
    if good.size == 0:
        raise ValueError("all samples non-finite")
    return {
        "peak": float(np.max(np.abs(good))),
        "rms": float(np.sqrt(np.mean(good**2))),
        "mean": float(np.mean(good)),
        "std": float(np.std(good)),
        "power": float(np.mean(good**2)),
        "zcr": float(np.mean(np.signbit(samples[1:, :]) != np.signbit(samples[:-1, :])) if len(samples) > 1 else 0),
        "zero_ratio": float(np.mean(good == 0)),
        "near_clip_ratio": float(np.mean(np.abs(good) >= clipping_level)),
        "nonfinite_count": int(flat.size - good.size),
    }


def inspect(project_root: Path, manifest: list[dict], cfg: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Inspect every manifest row and every unexpected file in the physical split trees."""
    metadata, audio, issues = [], [], []
    listed = {(Path(cfg["dataset_root"]) / Path(*Path(r["path"].replace("\\", "/")).parts[1:])).as_posix() for r in manifest}
    for split, folder in SPLIT_DIRS.items():
        root = project_root / cfg["dataset_root"] / folder
        if not root.exists():
            issues.append({"file_path": root.relative_to(project_root).as_posix(), "issue": "missing_split_directory", "detail": split})
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(project_root).as_posix()
            if path.suffix.lower() != ".wav":
                issues.append({"file_path": rel, "issue": "non_wav_file", "detail": split})
            elif rel not in listed:
                issues.append({"file_path": rel, "issue": "unlisted_wav", "detail": split})
    for row in manifest:
        original_rel = Path(row["path"].replace("\\", "/"))
        rel = (Path(cfg["dataset_root"]) / Path(*original_rel.parts[1:])).as_posix()
        path = project_root / rel
        split, speaker, label = row["official_split"], row["speaker_id"], row["label"].lower()
        item = {"sample_id": row["sample_id"], "file_path": rel, "file_name": path.name,
                "split": split, "speaker_id": speaker, "vowel_label": label, "gender": "",
                "sample_rate": "", "channels": "", "num_samples": "", "duration_seconds": "",
                "audio_format": "", "file_size_bytes": "", "is_valid": False, "error_message": "", "sha256": "", "pcm_sha256": ""}
        if split not in SPLIT_DIRS or path.parent.name != speaker or path.stem.lower() != label or label not in LABELS or path.suffix.lower() != ".wav":
            issues.append({"file_path": rel, "issue": "manifest_mismatch", "detail": f"{split}/{speaker}/{label}"})
        try:
            item["file_size_bytes"] = path.stat().st_size
            item["sha256"] = sha256_file(path)
            samples, rate, width, fmt = read_pcm(path)
            item["pcm_sha256"] = hashlib.sha256(np.asarray(samples * 32768, dtype="<i2").tobytes()).hexdigest()
            item.update(sample_rate=rate, channels=samples.shape[1], num_samples=samples.shape[0],
                        duration_seconds=samples.shape[0] / rate, audio_format=fmt, is_valid=True)
            q = quality(samples, cfg["clipping_level"])
            audio.append({"file_path": rel, "split": split, "speaker_id": speaker, "vowel_label": label, **q})
            for code, condition in (
                ("sample_rate_not_16000", rate != 16000), ("multichannel", samples.shape[1] > 1),
                ("near_silence", q["rms"] < cfg["silence_rms"]),
                ("near_clipping", q["near_clip_ratio"] >= cfg["clipping_ratio"]),
                ("dc_offset", abs(q["mean"]) >= cfg["dc_offset"]),
                ("nonfinite", q["nonfinite_count"] > 0),
            ):
                if condition:
                    issues.append({"file_path": rel, "issue": code, "detail": ""})
        except Exception as exc:
            item["is_valid"] = False
            item["error_message"] = f"{type(exc).__name__}: {exc}"
            code = "empty_wav" if str(exc) == "empty WAV" else "unreadable_wav"
            issues.append({"file_path": rel, "issue": code, "detail": item["error_message"]})
        metadata.append(item)
    # Duration/energy outliers use train distribution only; test cannot set thresholds.
    for field, source in (("duration_seconds", metadata), ("rms", audio)):
        values = np.array([float(r[field]) for r in source if r["split"] == "train" and r[field] != ""])
        if len(values) < 4:
            continue
        q1, q3 = np.percentile(values, [25, 75])
        low, high = q1 - cfg["iqr_factor"] * (q3-q1), q3 + cfg["iqr_factor"] * (q3-q1)
        for row in source:
            if row[field] != "" and (float(row[field]) < low or float(row[field]) > high):
                issues.append({"file_path": row["file_path"], "issue": f"{field}_outlier", "detail": f"train fence [{low:.6g}, {high:.6g}]"})
    return metadata, audio, issues


def integrity(metadata: list[dict]) -> dict:
    """Report overlap and duplicate groups without suppressing any row."""
    by_name, by_hash, by_pcm, by_label = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    speakers = defaultdict(set)
    for row in metadata:
        by_name[row["file_name"]].append(row["file_path"])
        if row["sha256"]:
            by_hash[row["sha256"]].append(row)
        if row["pcm_sha256"]:
            by_pcm[row["pcm_sha256"]].append(row)
        by_label[(row["split"], row["speaker_id"], row["vowel_label"])].append(row["file_path"])
        speakers[row["split"]].add(row["speaker_id"])
    duplicate_hashes = [[r["file_path"] for r in group] for group in by_hash.values() if len(group) > 1]
    cross_split_hashes = [group for group in duplicate_hashes if len({next(r["split"] for r in metadata if r["file_path"] == p) for p in group}) > 1]
    conflicting_labels = [[r["file_path"] for r in group] for group in by_hash.values() if len({r["vowel_label"] for r in group}) > 1]
    duplicate_pcm = [[r["file_path"] for r in group] for group in by_pcm.values() if len(group) > 1]
    return {"speaker_overlap": sorted(speakers["train"] & speakers["test"]),
            "duplicate_names": {k: v for k, v in by_name.items() if len(v) > 1},
            "duplicate_sha256_groups": duplicate_hashes, "cross_split_sha256_groups": cross_split_hashes,
            "same_content_different_label": conflicting_labels,
            "duplicate_pcm_groups": duplicate_pcm,
            "duplicate_speaker_labels": {"/".join(k): v for k, v in by_label.items() if len(v) > 1}}


def summarize(metadata: list[dict], audio: list[dict], issues: list[dict], expected: dict) -> dict:
    """Produce per-split and total statistics with explicit failure accounting."""
    result = {"expected": expected, "failure_policy": "Keep every expected manifest row; unreadable files remain failures and are excluded only from signal aggregates.", "groups": {}}
    for split in ("train", "test", "all"):
        rows = [r for r in metadata if split == "all" or r["split"] == split]
        aq = [r for r in audio if split == "all" or r["split"] == split]
        durations = np.array([r["duration_seconds"] for r in rows if r["is_valid"]], dtype=float)
        by_speaker = defaultdict(Counter)
        for r in rows:
            by_speaker[r["speaker_id"]][r["vowel_label"]] += 1
        stats = {"n_expected": expected.get(split, sum(expected.values())), "n_total": len(rows),
                 "n_success": sum(r["is_valid"] for r in rows), "n_failed": sum(not r["is_valid"] for r in rows),
                 "n_speakers": len(by_speaker), "label_counts": dict(Counter(r["vowel_label"] for r in rows)),
                 "speaker_label_counts": {k: dict(v) for k, v in sorted(by_speaker.items())},
                 "sample_rates": dict(Counter(str(r["sample_rate"]) for r in rows if r["is_valid"])),
                 "channels": dict(Counter(str(r["channels"]) for r in rows if r["is_valid"])),
                 "gender": "unverified from speaker code; omitted", "duration": {},
                 "missing_speaker_labels": {k: [label for label in LABELS if v[label] == 0] for k, v in sorted(by_speaker.items()) if any(v[label] == 0 for label in LABELS)},
                 "duplicate_speaker_labels": {k: {label: v[label] for label in LABELS if v[label] > 1} for k, v in sorted(by_speaker.items()) if any(v[label] > 1 for label in LABELS)},
                 "issue_counts": dict(Counter(r["issue"] for r in issues if split == "all" or r["file_path"] in {x["file_path"] for x in rows}))}
        if durations.size:
            stats["duration"] = {"min": float(durations.min()), "max": float(durations.max()),
                "mean": float(durations.mean()), "median": float(np.median(durations)),
                "std": float(durations.std()), "p5": float(np.percentile(durations, 5)),
                "p25": float(np.percentile(durations, 25)), "p75": float(np.percentile(durations, 75)),
                "p95": float(np.percentile(durations, 95)), "total_seconds": float(durations.sum())}
        stats["rms"] = {"mean": float(np.mean([r["rms"] for r in aq]))} if aq else {}
        result["groups"][split] = stats
    return result


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Write a deterministic UTF-8 CSV, including a header for empty issue sets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

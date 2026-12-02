"""Run the Stage 1 foundation on every configured vowel WAV."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from speechlab.data.manifest import load_vowel_manifest
from speechlab.features.deltas import add_deltas
from speechlab.features.fft import extract_fft
from speechlab.features.mfcc import extract_mfcc
from speechlab.preprocessing.audio import load_audio
from speechlab.preprocessing.endpoint import detect_speech
from speechlab.preprocessing.framing import FramingConfig, frame_signal, middle_third


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", nargs="?", default=".", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()

    failures: list[dict[str, str]] = []
    counts: collections.Counter[tuple[str, str]] = collections.Counter()
    frame_counts: list[int] = []
    rows = load_vowel_manifest(root, compute_hash=False)
    for row in rows:
        try:
            audio = load_audio(root / row.path, target_sample_rate=16000)
            endpoint = detect_speech(audio.waveform, audio.sample_rate)
            if not endpoint.detected:
                raise RuntimeError(endpoint.reason)
            stable = middle_third(endpoint.start_sample, endpoint.end_sample)
            segment = audio.waveform[stable[0] : stable[1]]
            frames = frame_signal(segment, audio.sample_rate, FramingConfig())
            spectrum = extract_fft(frames, 512)
            mfcc = extract_mfcc(segment, audio.sample_rate)
            dynamic = add_deltas(mfcc, 39)
            if spectrum.shape != (frames.shape[0], 512):
                raise RuntimeError(f"unexpected FFT shape: {spectrum.shape}")
            if dynamic.shape != (mfcc.shape[0], 39):
                raise RuntimeError(f"unexpected dynamic shape: {dynamic.shape}")
            counts[(row.split, row.label)] += 1
            frame_counts.append(mfcc.shape[0])
        except Exception as exc:
            failures.append(
                {"sample_id": row.sample_id, "error": f"{type(exc).__name__}: {exc}"}
            )

    report = {
        "processed": len(rows) - len(failures),
        "failed": len(failures),
        "failures": failures,
        "counts": {
            f"{split}/{label}": count
            for (split, label), count in sorted(counts.items())
        },
        "mfcc_frames_min": min(frame_counts) if frame_counts else None,
        "mfcc_frames_max": max(frame_counts) if frame_counts else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

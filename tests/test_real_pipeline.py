from pathlib import Path

from speechlab.data.manifest import load_vowel_manifest
from speechlab.features.deltas import add_deltas
from speechlab.features.fft import extract_fft
from speechlab.features.mfcc import extract_mfcc
from speechlab.preprocessing.audio import load_audio
from speechlab.preprocessing.endpoint import detect_speech
from speechlab.preprocessing.framing import FramingConfig, frame_signal, middle_third


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_one_real_train_file_per_label_through_foundation() -> None:
    rows = load_vowel_manifest(PROJECT_ROOT, compute_hash=False)
    chosen = {}
    for row in rows:
        if row.split == "train" and row.label not in chosen:
            chosen[row.label] = row
    assert set(chosen) == {"a", "e", "i", "o", "u"}

    for row in chosen.values():
        audio = load_audio(PROJECT_ROOT / row.path, target_sample_rate=16000)
        endpoint = detect_speech(audio.waveform, audio.sample_rate)
        assert endpoint.detected, (row.sample_id, endpoint.reason)
        stable = middle_third(endpoint.start_sample, endpoint.end_sample)
        segment = audio.waveform[stable[0] : stable[1]]
        frames = frame_signal(segment, audio.sample_rate, FramingConfig())
        spectrum = extract_fft(frames, 512)
        mfcc = extract_mfcc(segment, audio.sample_rate)
        dynamic = add_deltas(mfcc, 39)
        assert spectrum.shape == (frames.shape[0], 512)
        assert mfcc.shape[1] == 13
        assert dynamic.shape == (mfcc.shape[0], 39)

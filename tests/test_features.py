import numpy as np

from speechlab.features.deltas import add_deltas
from speechlab.features.fft import extract_fft
from speechlab.features.mfcc import extract_mfcc
from speechlab.preprocessing.framing import FramingConfig, frame_signal


def test_fft_has_full_requested_dimension_and_expected_peak() -> None:
    sample_rate = 16000
    n_fft = 512
    frequency = sample_rate * 16 / n_fft
    time = np.arange(400, dtype=np.float32) / sample_rate
    tone = np.sin(2 * np.pi * frequency * time)
    frames = frame_signal(
        tone,
        sample_rate,
        FramingConfig(frame_length_ms=25, hop_length_ms=10, window="rectangular"),
    )
    spectrum = extract_fft(frames, n_fft)
    assert spectrum.shape == (1, 512)
    assert int(np.argmax(spectrum[0, : n_fft // 2])) == 16
    assert np.allclose(spectrum[0, 16], spectrum[0, -16], rtol=1e-5)


def test_mfcc_and_delta_shapes() -> None:
    sample_rate = 16000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    waveform = 0.5 * np.sin(2 * np.pi * 220 * time)
    static = extract_mfcc(waveform, sample_rate)
    assert static.ndim == 2
    assert static.shape[1] == 13
    assert static.shape[0] > 10
    assert add_deltas(static, 13).shape == static.shape
    assert add_deltas(static, 26).shape == (static.shape[0], 26)
    assert add_deltas(static, 39).shape == (static.shape[0], 39)
    assert np.isfinite(add_deltas(static, 39)).all()


def test_short_sequence_delta_is_defined() -> None:
    static = np.ones((2, 13), dtype=np.float32)
    dynamic = add_deltas(static, 39)
    assert dynamic.shape == (2, 39)
    assert np.all(dynamic[:, 13:] == 0)

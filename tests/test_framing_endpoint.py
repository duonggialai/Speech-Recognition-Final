import numpy as np

from speechlab.preprocessing.endpoint import EndpointConfig, detect_speech
from speechlab.preprocessing.framing import (
    FramingConfig,
    frame_signal,
    middle_third,
)


def test_frame_shape_and_middle_third() -> None:
    waveform = np.zeros(8000, dtype=np.float32)
    frames = frame_signal(waveform, 16000, FramingConfig())
    assert frames.shape == (48, 400)
    assert middle_third(300, 1200) == (600, 900)


def test_endpoint_detects_tone_between_silence() -> None:
    sample_rate = 16000
    silence = np.zeros(int(0.2 * sample_rate), dtype=np.float32)
    time = np.arange(int(0.4 * sample_rate), dtype=np.float32) / sample_rate
    tone = 0.4 * np.sin(2 * np.pi * 220 * time)
    waveform = np.concatenate((silence, tone, silence))
    result = detect_speech(waveform, sample_rate, EndpointConfig())
    assert result.detected
    assert result.start_sample is not None and result.end_sample is not None
    assert 0.15 <= result.start_sample / sample_rate <= 0.23
    assert 0.57 <= result.end_sample / sample_rate <= 0.65


def test_endpoint_reports_silence_instead_of_falling_back() -> None:
    result = detect_speech(np.zeros(8000, dtype=np.float32), 16000)
    assert not result.detected
    assert result.status == "not_found"
    assert result.start_sample is None
    assert result.end_sample is None

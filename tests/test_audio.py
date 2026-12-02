from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from speechlab.preprocessing.audio import AudioLoadError, load_audio


def test_load_audio_downmixes_and_resamples(tmp_path: Path) -> None:
    source_rate = 8000
    time = np.arange(source_rate, dtype=np.float32) / source_rate
    left = 0.5 * np.sin(2 * np.pi * 220 * time)
    right = 0.5 * np.sin(2 * np.pi * 440 * time)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack((left, right)), source_rate, subtype="PCM_16")

    sample = load_audio(path, target_sample_rate=16000)
    assert sample.original_channels == 2
    assert sample.original_sample_rate == 8000
    assert sample.sample_rate == 16000
    assert sample.waveform.ndim == 1
    assert abs(len(sample.waveform) - 16000) <= 1
    assert np.isfinite(sample.waveform).all()


def test_load_audio_can_reject_stereo(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    sf.write(path, np.zeros((100, 2), dtype=np.float32), 16000)
    with pytest.raises(AudioLoadError, match="expected mono"):
        load_audio(path, mono_policy="reject")

"""Frame extraction and stable middle-third selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class FramingError(ValueError):
    """Raised when a signal cannot be framed under the configured policy."""


@dataclass(frozen=True)
class FramingConfig:
    frame_length_ms: float = 25.0
    hop_length_ms: float = 10.0
    window: str = "hamming"
    center: bool = False
    pad_end: bool = False


def samples_from_ms(milliseconds: float, sample_rate: int) -> int:
    if milliseconds <= 0 or sample_rate <= 0:
        raise FramingError("milliseconds and sample_rate must be positive")
    return max(1, int(round(milliseconds * sample_rate / 1000.0)))


def _window(name: str, length: int) -> np.ndarray:
    normalized = name.lower()
    if normalized == "hamming":
        return np.hamming(length).astype(np.float32)
    if normalized in {"rectangular", "boxcar", "none"}:
        return np.ones(length, dtype=np.float32)
    raise FramingError(f"unsupported window: {name}")


def frame_signal(
    waveform: np.ndarray,
    sample_rate: int,
    config: FramingConfig | None = None,
    *,
    apply_window: bool = True,
) -> np.ndarray:
    cfg = config or FramingConfig()
    signal = np.asarray(waveform, dtype=np.float32)
    if signal.ndim != 1:
        raise FramingError(f"expected mono 1-D waveform, got shape {signal.shape}")
    if signal.size == 0:
        raise FramingError("cannot frame an empty waveform")

    frame_length = samples_from_ms(cfg.frame_length_ms, sample_rate)
    hop_length = samples_from_ms(cfg.hop_length_ms, sample_rate)
    if cfg.center:
        left = frame_length // 2
        right = frame_length - left
        signal = np.pad(signal, (left, right), mode="reflect")

    if signal.size < frame_length:
        if not cfg.pad_end:
            raise FramingError(
                f"signal has {signal.size} samples, shorter than frame {frame_length}"
            )
        signal = np.pad(signal, (0, frame_length - signal.size))

    remainder = (signal.size - frame_length) % hop_length
    if cfg.pad_end and remainder:
        signal = np.pad(signal, (0, hop_length - remainder))

    frame_count = 1 + (signal.size - frame_length) // hop_length
    starts = np.arange(frame_count)[:, None] * hop_length
    offsets = np.arange(frame_length)[None, :]
    frames = signal[starts + offsets]
    if apply_window:
        frames = frames * _window(cfg.window, frame_length)[None, :]
    return np.ascontiguousarray(frames, dtype=np.float32)


def middle_third(start_sample: int, end_sample: int) -> tuple[int, int]:
    if start_sample < 0 or end_sample <= start_sample:
        raise FramingError(
            f"invalid interval: start={start_sample}, end={end_sample}"
        )
    length = end_sample - start_sample
    stable_start = start_sample + length // 3
    stable_end = start_sample + (2 * length) // 3
    if stable_end <= stable_start:
        raise FramingError("middle third is empty")
    return stable_start, stable_end

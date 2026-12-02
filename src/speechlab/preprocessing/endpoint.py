"""Configurable energy-based speech/silence endpoint detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .framing import FramingConfig, frame_signal, samples_from_ms


@dataclass(frozen=True)
class EndpointConfig:
    frame_length_ms: float = 25.0
    hop_length_ms: float = 10.0
    edge_fraction: float = 0.15
    noise_multiplier: float = 5.0
    relative_floor: float = 0.05
    minimum_speech_ms: float = 80.0
    maximum_gap_ms: float = 30.0
    padding_ms: float = 20.0


@dataclass(frozen=True)
class EndpointResult:
    status: str
    reason: str
    start_sample: int | None
    end_sample: int | None
    threshold: float
    noise_energy: float
    peak_energy: float
    frame_energy: np.ndarray
    speech_mask: np.ndarray

    @property
    def detected(self) -> bool:
        return self.status == "ok"


def _fill_short_gaps(mask: np.ndarray, maximum_gap_frames: int) -> np.ndarray:
    result = mask.copy()
    if maximum_gap_frames <= 0:
        return result
    speech = np.flatnonzero(result)
    for left, right in zip(speech[:-1], speech[1:]):
        gap = right - left - 1
        if 0 < gap <= maximum_gap_frames:
            result[left + 1 : right] = True
    return result


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(mask.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def detect_speech(
    waveform: np.ndarray,
    sample_rate: int,
    config: EndpointConfig | None = None,
) -> EndpointResult:
    cfg = config or EndpointConfig()
    signal = np.asarray(waveform, dtype=np.float32)
    if signal.ndim != 1 or signal.size == 0 or not np.isfinite(signal).all():
        return EndpointResult(
            status="error",
            reason="waveform must be finite, non-empty, and mono",
            start_sample=None,
            end_sample=None,
            threshold=0.0,
            noise_energy=0.0,
            peak_energy=0.0,
            frame_energy=np.empty(0, dtype=np.float32),
            speech_mask=np.empty(0, dtype=bool),
        )

    framing = FramingConfig(
        frame_length_ms=cfg.frame_length_ms,
        hop_length_ms=cfg.hop_length_ms,
        window="rectangular",
        center=False,
        pad_end=True,
    )
    frames = frame_signal(signal, sample_rate, framing, apply_window=False)
    energy = np.mean(frames.astype(np.float64) ** 2, axis=1).astype(np.float32)
    peak_energy = float(np.max(energy, initial=0.0))
    if peak_energy <= np.finfo(np.float32).eps:
        return EndpointResult(
            status="not_found",
            reason="signal energy is zero",
            start_sample=None,
            end_sample=None,
            threshold=0.0,
            noise_energy=0.0,
            peak_energy=peak_energy,
            frame_energy=energy,
            speech_mask=np.zeros_like(energy, dtype=bool),
        )

    edge_count = max(1, int(round(len(energy) * cfg.edge_fraction)))
    edge_count = min(edge_count, max(1, len(energy) // 2))
    edge_energy = np.concatenate((energy[:edge_count], energy[-edge_count:]))
    noise_energy = float(np.median(edge_energy))
    threshold = max(
        noise_energy * cfg.noise_multiplier,
        peak_energy * cfg.relative_floor,
        float(np.finfo(np.float32).eps),
    )
    mask = energy >= threshold
    hop_samples = samples_from_ms(cfg.hop_length_ms, sample_rate)
    frame_samples = samples_from_ms(cfg.frame_length_ms, sample_rate)
    maximum_gap_frames = int(round(cfg.maximum_gap_ms / cfg.hop_length_ms))
    mask = _fill_short_gaps(mask, maximum_gap_frames)

    minimum_frames = max(1, int(np.ceil(cfg.minimum_speech_ms / cfg.hop_length_ms)))
    candidates = [run for run in _runs(mask) if run[1] - run[0] >= minimum_frames]
    if not candidates:
        return EndpointResult(
            status="not_found",
            reason="no contiguous region meets minimum speech duration",
            start_sample=None,
            end_sample=None,
            threshold=threshold,
            noise_energy=noise_energy,
            peak_energy=peak_energy,
            frame_energy=energy,
            speech_mask=mask,
        )

    start_frame, end_frame = max(candidates, key=lambda run: run[1] - run[0])
    padding = samples_from_ms(cfg.padding_ms, sample_rate)
    start_sample = max(0, start_frame * hop_samples - padding)
    end_sample = min(
        signal.size,
        (end_frame - 1) * hop_samples + frame_samples + padding,
    )
    return EndpointResult(
        status="ok",
        reason="",
        start_sample=int(start_sample),
        end_sample=int(end_sample),
        threshold=threshold,
        noise_energy=noise_energy,
        peak_energy=peak_energy,
        frame_energy=energy,
        speech_mask=mask,
    )

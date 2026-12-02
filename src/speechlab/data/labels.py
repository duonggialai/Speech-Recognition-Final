"""Label constants and validation helpers."""

from __future__ import annotations

VOWEL_LABELS: tuple[str, ...] = ("a", "e", "i", "o", "u")


def validate_vowel_label(label: str) -> str:
    normalized = label.strip().lower()
    if normalized not in VOWEL_LABELS:
        raise ValueError(f"unsupported vowel label: {label!r}")
    return normalized

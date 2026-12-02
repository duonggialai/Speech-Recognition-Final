"""Configuration loading with explicit project-relative inheritance."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is invalid."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings without mutating either input."""

    merged: dict[str, Any] = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path, project_root: str | Path | None = None) -> dict[str, Any]:
    """Load YAML and resolve an optional ``inherits`` path from project root."""

    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise ConfigError(f"config file does not exist: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"top-level config must be a mapping: {config_path}")

    inherited = raw.pop("inherits", None)
    if inherited is None:
        return raw

    root = Path(project_root).resolve() if project_root else config_path.parent.parent
    inherited_path = Path(inherited)
    if not inherited_path.is_absolute():
        inherited_path = root / inherited_path
    parent = load_config(inherited_path, project_root=root)
    return deep_merge(parent, raw)

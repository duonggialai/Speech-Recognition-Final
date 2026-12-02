"""Content-addressed NumPy feature cache."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def feature_cache_key(
    source_sha256: str,
    config: Mapping[str, Any],
    *,
    pipeline_version: str,
) -> str:
    payload = {
        "source_sha256": source_sha256,
        "config": config,
        "pipeline_version": pipeline_version,
    }
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FeatureCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path_for(self, key: str) -> Path:
        if len(key) != 64 or any(character not in "0123456789abcdef" for character in key):
            raise ValueError("cache key must be a lowercase SHA-256 hex digest")
        return self.root / key[:2] / f"{key}.npz"

    def load(self, key: str) -> tuple[np.ndarray, dict[str, Any]] | None:
        path = self.path_for(key)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as bundle:
            features = np.asarray(bundle["features"])
            metadata = json.loads(str(bundle["metadata"].item()))
        return features, metadata

    def save(
        self,
        key: str,
        features: np.ndarray,
        metadata: Mapping[str, Any],
    ) -> Path:
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".npz", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(
                stream,
                features=np.asarray(features),
                metadata=json.dumps(metadata, sort_keys=True, ensure_ascii=False),
            )
        temporary.replace(path)
        return path

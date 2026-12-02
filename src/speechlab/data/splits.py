"""Speaker-grouped validation splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

from .manifest import ManifestRow


@dataclass(frozen=True)
class Fold:
    fold: int
    train_indices: np.ndarray
    validation_indices: np.ndarray
    train_speakers: tuple[str, ...]
    validation_speakers: tuple[str, ...]


def make_group_folds(
    rows: Sequence[ManifestRow],
    n_splits: int = 5,
    *,
    seed: int = 42,
    shuffle: bool = True,
) -> list[Fold]:
    if not rows:
        raise ValueError("cannot split an empty manifest")
    groups = np.asarray([row.speaker_id for row in rows])
    labels = np.asarray([row.label for row in rows])
    unique_groups = np.unique(groups)
    if n_splits < 2 or n_splits > len(unique_groups):
        raise ValueError(
            f"n_splits must be between 2 and {len(unique_groups)}, got {n_splits}"
        )

    splitter = GroupKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=seed if shuffle else None,
    )
    folds: list[Fold] = []
    for fold_number, (train_index, validation_index) in enumerate(
        splitter.split(np.zeros(len(rows)), labels, groups), start=1
    ):
        train_speakers = tuple(sorted(set(groups[train_index])))
        validation_speakers = tuple(sorted(set(groups[validation_index])))
        if set(train_speakers) & set(validation_speakers):
            raise RuntimeError(f"speaker leakage detected in fold {fold_number}")
        folds.append(
            Fold(
                fold=fold_number,
                train_indices=train_index,
                validation_indices=validation_index,
                train_speakers=train_speakers,
                validation_speakers=validation_speakers,
            )
        )
    return folds

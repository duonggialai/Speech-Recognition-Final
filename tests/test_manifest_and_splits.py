from pathlib import Path

from speechlab.data.manifest import load_vowel_manifest, manifest_summary
from speechlab.data.splits import make_group_folds


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_real_vowel_manifest_is_exactly_21_by_21() -> None:
    rows = load_vowel_manifest(PROJECT_ROOT, compute_hash=False)
    summary = manifest_summary(rows)
    assert summary["total"] == 210
    assert summary["train"] == {
        "files": 105,
        "speakers": 21,
        "labels": {"a": 21, "e": 21, "i": 21, "o": 21, "u": 21},
        "failed": 0,
    }
    assert summary["test"] == {
        "files": 105,
        "speakers": 21,
        "labels": {"a": 21, "e": 21, "i": 21, "o": 21, "u": 21},
        "failed": 0,
    }
    assert not ({row.speaker_id for row in rows if row.split == "train"} & {
        row.speaker_id for row in rows if row.split == "test"
    })


def test_group_folds_never_leak_a_speaker() -> None:
    rows = [
        row
        for row in load_vowel_manifest(PROJECT_ROOT, compute_hash=False)
        if row.split == "train"
    ]
    folds = make_group_folds(rows, n_splits=5, seed=42)
    assert len(folds) == 5
    seen_validation = set()
    for fold in folds:
        assert not (set(fold.train_speakers) & set(fold.validation_speakers))
        train_labels = {rows[index].label for index in fold.train_indices}
        validation_labels = {rows[index].label for index in fold.validation_indices}
        assert train_labels == {"a", "e", "i", "o", "u"}
        assert validation_labels == {"a", "e", "i", "o", "u"}
        seen_validation.update(fold.validation_speakers)
    assert len(seen_validation) == 21

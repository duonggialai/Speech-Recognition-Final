from pathlib import Path

from speechlab.config import deep_merge, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_deep_merge_does_not_drop_nested_values() -> None:
    merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}})
    assert merged == {"a": {"b": 3, "c": 2}}


def test_task_config_inherits_common_config() -> None:
    config = load_config(
        PROJECT_ROOT / "assignments/bt1/config.yaml", project_root=PROJECT_ROOT
    )
    assert config["task"] == "bt1"
    assert config["data"]["vowels"]["split_manifest"] == "configs/vowel_split.csv"
    assert config["framing"]["frame_length_ms"] == 25.0

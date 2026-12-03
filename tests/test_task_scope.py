from tools.check_task_scope import find_violations, is_allowed


def test_task_member_can_only_edit_own_area() -> None:
    assert is_allowed("bt1", "configs/bt1.yaml")
    assert is_allowed("bt1", "src/speechlab/tasks/bt1/pipeline.py")
    assert is_allowed("bt1", "experiments/bt1/run.py")
    assert is_allowed("bt1", "tests/tasks/bt1/test_pipeline.py")
    assert is_allowed("bt1", "docs/tasks/bt1/results.md")

    violations = find_violations(
        "bt1",
        [
            "src/speechlab/tasks/bt2/pipeline.py",
            "src/speechlab/features/fft.py",
            "configs/common.yaml",
            "README.md",
        ],
    )
    assert violations == [
        "README.md",
        "configs/common.yaml",
        "src/speechlab/features/fft.py",
        "src/speechlab/tasks/bt2/pipeline.py",
    ]

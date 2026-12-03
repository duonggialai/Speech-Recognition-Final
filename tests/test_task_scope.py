from tools.check_task_scope import find_violations, is_allowed


def test_task_member_can_only_edit_own_area() -> None:
    assert is_allowed("bt1", "assignments/bt1/config.yaml")
    assert is_allowed("bt1", "assignments/bt1/pipeline.py")
    assert is_allowed("bt1", "assignments/bt1/tests/test_pipeline.py")
    assert is_allowed("bt1", "assignments/bt1/docs/WORKLOG.md")

    violations = find_violations(
        "bt1",
        [
            "assignments/bt2/pipeline.py",
            "src/speechlab/features/fft.py",
            "configs/common.yaml",
            "README.md",
        ],
    )
    assert violations == [
        "README.md",
        "assignments/bt2/pipeline.py",
        "configs/common.yaml",
        "src/speechlab/features/fft.py",
    ]

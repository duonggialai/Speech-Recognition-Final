import json
from pathlib import Path

from speechlab.cli import main


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_audit_cli_exports_reproducibility_artifacts(
    tmp_path: Path, capsys
) -> None:
    exit_code = main(
        [
            "--project-root",
            str(PROJECT_ROOT),
            "audit",
            "--config",
            "configs/common.yaml",
            "--output",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["train"]["files"] == 105
    assert printed["test"]["files"] == 105
    assert (tmp_path / "dataset_manifest.csv").is_file()
    assert (tmp_path / "environment.json").is_file()
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "config.yaml").is_file()
    assert (tmp_path / "split_manifest.csv").is_file()
    assert (tmp_path / "RUN_SUMMARY.md").is_file()

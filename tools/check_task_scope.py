"""Reject files outside the ownership boundary of one assignment."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import PurePosixPath
from typing import Iterable, Sequence


TASKS = ("bt1", "bt2", "bt3", "bt4")


def allowed_paths(task: str) -> tuple[str, ...]:
    """Return the exact file/prefix ownership rules for one assignment."""

    if task not in TASKS:
        raise ValueError(f"unknown task: {task}")
    return (
        f"configs/{task}.yaml",
        f"src/speechlab/tasks/{task}/",
        f"experiments/{task}/",
        f"tests/tasks/{task}/",
        f"docs/tasks/{task}/",
    )


def normalize_path(path: str) -> str:
    return PurePosixPath(path.replace("\\", "/")).as_posix().lstrip("./")


def is_allowed(task: str, path: str) -> bool:
    normalized = normalize_path(path)
    for rule in allowed_paths(task):
        if rule.endswith("/") and normalized.startswith(rule):
            return True
        if normalized == rule:
            return True
    return False


def find_violations(task: str, paths: Iterable[str]) -> list[str]:
    return sorted(
        {normalize_path(path) for path in paths if path and not is_allowed(task, path)}
    )


def _git_lines(*args: str) -> list[str]:
    result = subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def changed_paths(base: str, head: str, include_worktree: bool) -> list[str]:
    paths = set(_git_lines("diff", "--name-only", "--diff-filter=ACMR", f"{base}...{head}"))
    if include_worktree:
        paths.update(_git_lines("diff", "--name-only", "--diff-filter=ACMR"))
        paths.update(
            _git_lines("diff", "--cached", "--name-only", "--diff-filter=ACMR")
        )
        paths.update(_git_lines("ls-files", "--others", "--exclude-standard"))
    return sorted(paths)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument(
        "--committed-only",
        action="store_true",
        help="ignore staged, unstaged and untracked working-tree files",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        paths = changed_paths(args.base, args.head, not args.committed_only)
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.strip() if exc.stderr else str(exc)
        print(f"scope check could not read git diff: {message}")
        return 2

    violations = find_violations(args.task, paths)
    if violations:
        print(f"SCOPE FAIL: {args.task} changed files outside its ownership:")
        for path in violations:
            print(f"- {path}")
        return 1

    print(f"SCOPE PASS: {args.task}; {len(paths)} changed file(s) are allowed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

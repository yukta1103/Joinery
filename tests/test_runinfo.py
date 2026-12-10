from __future__ import annotations

import re
from pathlib import Path

from joinery.runinfo import environment_report, git_commit

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_environment_report_never_raises_and_has_keys() -> None:
    report = environment_report()
    for key in ("python", "torch", "transformers", "bitsandbytes", "sqlglot", "cuda_available", "gpus"):
        assert key in report
    assert report["sqlglot"] is not None


def test_git_commit_of_repo() -> None:
    commit = git_commit(REPO_ROOT)
    assert commit is not None and re.fullmatch(r"[0-9a-f]{40}(-dirty)?", commit)


def test_git_commit_outside_git(tmp_path: Path) -> None:
    assert git_commit(tmp_path) is None

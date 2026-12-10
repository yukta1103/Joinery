"""Environment and code-version facts recorded with every run."""

from __future__ import annotations

import importlib
import platform
import subprocess
from pathlib import Path
from typing import Any


def _version(module: str) -> str | None:
    try:
        return getattr(importlib.import_module(module), "__version__", "unknown")
    except ImportError:
        return None


def environment_report() -> dict[str, Any]:
    """Python, library versions and GPUs. Missing libraries are reported as None, never raised."""
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": _version("torch"),
        "transformers": _version("transformers"),
        "bitsandbytes": _version("bitsandbytes"),
        "accelerate": _version("accelerate"),
        "sqlglot": _version("sqlglot"),
        "cuda_available": False,
        "gpus": [],
    }
    if report["torch"] is not None:
        import torch

        report["cuda_available"] = torch.cuda.is_available()
        report["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                report["gpus"].append(
                    {"index": index, "name": props.name, "memory_gb": round(props.total_memory / 2**30, 2)}
                )
    return report


def git_commit(repo_dir: str | Path) -> str | None:
    """Commit hash of the code checkout (with ``-dirty`` if modified), or None outside git."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit}-dirty" if dirty else commit

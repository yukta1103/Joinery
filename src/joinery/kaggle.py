"""Locating the Spider release inside a Kaggle input tree.

Kaggle auto-extracts an uploaded zip under ``/kaggle/input/<dataset-slug>/``, and the slug (and
sometimes an extra nesting level) depends on how the dataset was created. Instead of hardcoding a
path, :func:`find_spider_root` searches for the folder that holds ``tables.json`` next to a
``database/`` directory.
"""

from __future__ import annotations

import os
from pathlib import Path


class SpiderRootError(RuntimeError):
    """The Spider root could not be determined unambiguously."""


def _is_spider_root(path: Path) -> bool:
    return (path / "tables.json").is_file() and (path / "database").is_dir()


def find_spider_root(search_root: str | Path, max_depth: int = 4) -> Path:
    """Return the single folder under ``search_root`` containing ``tables.json`` and ``database/``.

    The search goes at most ``max_depth`` levels below ``search_root`` and never descends into a
    ``database``/``test_database`` folder (166+ database subfolders, never a root).

    Raises:
        SpiderRootError: If no candidate or more than one candidate is found. The message lists
            what was searched or every candidate, so the right path can be set by hand with
            ``--set data.spider_dir=...``.
    """
    root = Path(search_root)
    if not root.is_dir():
        raise SpiderRootError(f"search root {root} does not exist; is the Spider dataset attached?")
    candidates: list[Path] = []
    base_depth = len(root.parts)
    for dirpath, dirnames, _ in os.walk(root):
        current = Path(dirpath)
        if _is_spider_root(current):
            candidates.append(current)
        if len(current.parts) - base_depth >= max_depth:
            dirnames.clear()
        else:
            dirnames[:] = sorted(d for d in dirnames if d not in ("database", "test_database"))
    if not candidates:
        raise SpiderRootError(
            f"no folder containing tables.json and database/ found under {root} (searched "
            f"{max_depth} levels). Attach the Spider dataset as a notebook input, or set "
            "data.spider_dir by hand."
        )
    if len(candidates) > 1:
        listed = "\n  ".join(str(c) for c in sorted(candidates))
        raise SpiderRootError(
            f"found {len(candidates)} Spider roots under {root}:\n  {listed}\n"
            "Detach the extra dataset or set data.spider_dir to the one you want."
        )
    return candidates[0]

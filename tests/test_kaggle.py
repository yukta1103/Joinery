from __future__ import annotations

from pathlib import Path

import pytest

from joinery.kaggle import SpiderRootError, find_spider_root


def make_root(path: Path) -> Path:
    (path / "database" / "db1").mkdir(parents=True)
    (path / "tables.json").write_text("[]")
    return path


def test_finds_root_under_any_slug(tmp_path: Path) -> None:
    root = make_root(tmp_path / "input" / "my-spider-upload" / "spider_data")
    assert find_spider_root(tmp_path / "input") == root


def test_finds_root_directly_under_slug(tmp_path: Path) -> None:
    # Kaggle may extract the zip's contents straight into the dataset folder.
    root = make_root(tmp_path / "input" / "spider-data")
    assert find_spider_root(tmp_path / "input") == root


def test_ignores_test_database_and_unrelated_inputs(tmp_path: Path) -> None:
    root = make_root(tmp_path / "input" / "spider" / "spider_data")
    (root / "test_database" / "db9").mkdir(parents=True)
    (root / "test_tables.json").write_text("[]")
    (tmp_path / "input" / "other-dataset" / "files").mkdir(parents=True)
    (tmp_path / "input" / "other-dataset" / "tables.json").write_text("[]")  # no database/
    assert find_spider_root(tmp_path / "input") == root


def test_no_candidate_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "input" / "empty").mkdir(parents=True)
    with pytest.raises(SpiderRootError, match="no folder containing tables.json and database/"):
        find_spider_root(tmp_path / "input")


def test_missing_search_root_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(SpiderRootError, match="does not exist"):
        find_spider_root(tmp_path / "nope")


def test_multiple_candidates_are_listed(tmp_path: Path) -> None:
    a = make_root(tmp_path / "input" / "spider-v1" / "spider_data")
    b = make_root(tmp_path / "input" / "spider-v2" / "spider_data")
    with pytest.raises(SpiderRootError, match="found 2 Spider roots") as info:
        find_spider_root(tmp_path / "input")
    assert str(a) in str(info.value) and str(b) in str(info.value)


def test_depth_limit(tmp_path: Path) -> None:
    make_root(tmp_path / "input" / "a" / "b" / "c" / "d" / "spider_data")
    with pytest.raises(SpiderRootError):
        find_spider_root(tmp_path / "input", max_depth=3)

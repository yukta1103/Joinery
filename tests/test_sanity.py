from __future__ import annotations

from typing import Any

import pytest

from joinery.config import SanityConfig
from joinery.sanity import check_outputs, is_repetitive

NORMAL = (
    "We need the names of singers older than 30, so we filter the singer table on age and "
    "return the name column.\n```sql\nSELECT name FROM singer WHERE age > 30\n```"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (NORMAL, False),
        ("!" * 200, True),
        ("! ! ! ! " * 40, True),
        ("SELECT name FROM singer " * 20, True),
        ("short !!!", False),
        ("", False),
        ("The the the", False),  # too short to judge
    ],
)
def test_is_repetitive(text: str, expected: bool) -> None:
    assert is_repetitive(text) is expected


def record(example_id: str, output: str, status: str = "ok", excluded: bool = False) -> dict[str, Any]:
    return {"example_id": example_id, "output": output, "extraction_status": status, "excluded": excluded}


def test_healthy_outputs_not_flagged() -> None:
    records = [record(f"dev_{i:05d}", NORMAL) for i in range(20)]
    report = check_outputs(records, SanityConfig())
    assert not report["degenerate"] and report["flags"] == []
    assert report["n_checked"] == 20 and report["n_empty"] == report["n_repetitive"] == 0


def test_garbage_run_flagged_with_examples() -> None:
    records = [record(f"dev_{i:05d}", "!" * 300, status="no_block") for i in range(10)]
    records += [record("dev_00099", "", status="no_block")]
    report = check_outputs(records, SanityConfig())
    assert report["degenerate"]
    assert report["n_repetitive"] == 10 and report["n_empty"] == 1 and report["n_no_block"] == 11
    assert len(report["flags"]) == 3
    assert report["example_ids"]["empty"] == ["dev_00099"]
    assert len(report["example_ids"]["repetitive"]) == 5


def test_thresholds_are_respected() -> None:
    records = [record(f"dev_{i:05d}", NORMAL) for i in range(19)] + [record("dev_00019", "")]
    assert not check_outputs(records, SanityConfig(max_empty_fraction=0.05))["degenerate"]  # 5% is not > 5%
    assert check_outputs(records, SanityConfig(max_empty_fraction=0.04))["degenerate"]


def test_no_block_fraction_flag() -> None:
    records = [record(f"dev_{i:05d}", "I think the answer is name.", status="no_block") for i in range(4)]
    records += [record(f"dev_{i:05d}", NORMAL) for i in range(4, 10)]
    report = check_outputs(records, SanityConfig(max_no_block_fraction=0.3))
    assert report["degenerate"] and report["n_no_block"] == 4
    assert "no block" in report["flags"][0]


def test_excluded_records_ignored() -> None:
    records = [record("dev_00000", NORMAL), {**record("dev_00001", None), "excluded": True}]
    report = check_outputs(records, SanityConfig())
    assert report["n_checked"] == 1 and not report["degenerate"]


def test_empty_record_list() -> None:
    report = check_outputs([], SanityConfig())
    assert report["n_checked"] == 0 and not report["degenerate"]


@pytest.mark.parametrize("bad", [{"max_empty_fraction": 1.5}, {"early_check_examples": 0}])
def test_sanity_config_validation(bad: dict) -> None:
    with pytest.raises(ValueError):
        SanityConfig(**bad)

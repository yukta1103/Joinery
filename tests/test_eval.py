"""End-to-end tests of the evaluation runner with a fake generator (no model, no GPU)."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import MINI_DEV

from joinery.config import EvalConfig, build_dataclass
from joinery.eval import CONFIG_FILE, METRICS_FILE, PREDICTIONS_FILE, read_records, rescore, run_eval
from joinery.generation import Generation
from joinery.metrics import format_headline
from joinery.report import format_run_summary, pick_samples
from joinery.runstats import RUN_STATS_FILE, load_run_stats, totals
from joinery.prompts import Message

# Canned outputs keyed by question: correct, wrong result, schema error, no block, truncated,
# (index 5 is the broken gold) and swapped columns (correct by default, wrong when strict).
OUTPUTS = {
    MINI_DEV[0][0]: "Count rows.\n```sql\nSELECT count(*) FROM singer;\n```",
    MINI_DEV[1][0]: "Order by age.\n```sql\nSELECT name FROM singer ORDER BY age DESC\n```",
    MINI_DEV[2][0]: "```sql\nSELECT DISTINCT countries FROM singer\n```",
    MINI_DEV[3][0]: "SELECT venue FROM concert WHERE year = 2015",
    MINI_DEV[4][0]: "Average.\n```sql\nSELECT avg(net_worth) FROM singer",
    MINI_DEV[6][0]: "Names and ages.\n```sql\nSELECT age, name FROM singer\n```",
}
TRUNCATED = {MINI_DEV[4][0]}


FAKE_PEAK = {"cuda:0": 3 * 2**30, "cuda:1": 0}


class FakeGenerator:
    """Answers from ``OUTPUTS``. Can be told to crash after a number of generate calls, or to
    answer everything with ``garbage`` (imitating fp16 overflow output)."""

    def __init__(
        self, crash_after: int | None = None, garbage: str | None = None, devices: list[str] | None = None
    ) -> None:
        self.crash_after = crash_after
        self.garbage = garbage
        self.devices = devices or ["cuda:0"]
        self.generated: list[str] = []
        self.calls = 0

    def render_prompt(self, messages: list[Message]) -> str:
        return "\n".join(m["content"] for m in messages)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompts: Sequence[str]) -> list[Generation]:
        if self.crash_after is not None and self.calls >= self.crash_after:
            raise RuntimeError("simulated session timeout")
        self.calls += 1
        results = []
        for prompt in prompts:
            question = prompt.rsplit("Question: ", 1)[1]
            self.generated.append(question)
            text = self.garbage if self.garbage is not None else OUTPUTS[question]
            results.append(Generation(text, len(text.split()), truncated=question in TRUNCATED))
        return results

    def describe(self) -> dict[str, Any]:
        return {"model": "fake"}

    def model_devices(self) -> list[str]:
        return list(self.devices)

    def peak_memory_per_gpu(self) -> dict[str, int]:
        return dict(FAKE_PEAK)


def make_config(spider_dir: Path, output_dir: Path, **overrides: Any) -> EvalConfig:
    data: dict[str, Any] = {
        "run_name": "fake_run",
        "seed": 0,
        "output_dir": str(output_dir),
        "data": {"spider_dir": str(spider_dir), "split": "dev"},
        "model": {"name_or_path": "fake"},
        "generation": {"batch_size": 2, "max_new_tokens": 64, "repetition_penalty": 1.0},
        "prompt": {"sample_rows": 2, "max_value_chars": 30, "warn_prompt_tokens": 50},
        "execution": {"timeout_s": 2.0, "max_rows": 1000},
        "comparison": {"float_digits": 6},
        "reward": {"parse_reward": 0.1, "execute_reward": 0.3, "match_reward": 1.0},
    }
    for key, value in overrides.items():
        section, _, field = key.partition("__")
        if field:
            data[section][field] = value
        else:
            data[section] = value
    return build_dataclass(EvalConfig, data)


def by_question(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["question"]: r for r in records}


def test_full_run(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    generator = FakeGenerator()
    metrics = run_eval(cfg, lambda: generator)

    run_dir = tmp_path / "results" / "fake_run"
    records = by_question(read_records(run_dir / PREDICTIONS_FILE))
    assert len(records) == len(MINI_DEV)

    assert records[MINI_DEV[0][0]]["correct"] and records[MINI_DEV[0][0]]["error_type"] is None
    wrong_order = records[MINI_DEV[1][0]]
    assert wrong_order["gold_ordered"] and wrong_order["error_type"] == "wrong_result"
    assert wrong_order["reward"] == 0.3
    assert wrong_order["ordered_mismatch_multiset_match"], "right rows, wrong order"
    assert records[MINI_DEV[2][0]]["error_type"] == "schema"
    assert records[MINI_DEV[3][0]]["error_type"] == "no_block"
    truncated = records[MINI_DEV[4][0]]
    assert truncated["correct"] and truncated["extraction_status"] == "unclosed_fence"
    assert truncated["truncated"]
    excluded = records[MINI_DEV[5][0]]
    assert excluded["excluded"] and "no such table" in excluded["exclusion_reason"]
    assert excluded["output"] is None
    swapped = records[MINI_DEV[6][0]]
    assert swapped["correct"] and not swapped["correct_strict"]
    assert swapped["error_type"] is None and swapped["reward"] == 1.0
    assert records[MINI_DEV[0][0]]["correct_strict"]

    # The excluded example is never sent to the model.
    assert MINI_DEV[5][0] not in generator.generated

    assert metrics["complete"]
    assert metrics["n_scored"] == 6 and metrics["n_excluded"] == 1
    assert metrics["n_correct"] == 3 and metrics["n_correct_strict"] == 2
    assert metrics["execution_accuracy"] == pytest.approx(3 / 6)
    assert metrics["execution_accuracy_strict"] == pytest.approx(2 / 6)
    assert metrics["execution_accuracy_incl_excluded"] == pytest.approx(3 / 7)
    assert metrics["by_difficulty"]["easy"] == {
        "n": 6,
        "correct": 3,
        "accuracy": pytest.approx(0.5),
        "correct_strict": 2,
        "accuracy_strict": pytest.approx(2 / 6),
    }
    assert metrics["error_types"] == {"correct": 3, "wrong_result": 1, "schema": 1, "no_block": 1}
    assert metrics["n_truncated"] == 1
    assert metrics["n_order_only_mismatch"] == 1
    assert json.loads((run_dir / METRICS_FILE).read_text()) == metrics
    assert yaml.safe_load((run_dir / CONFIG_FILE).read_text())["run_name"] == "fake_run"


def test_record_has_all_fields(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    run_eval(cfg, FakeGenerator)
    records = read_records(cfg.run_dir() / PREDICTIONS_FILE)
    keys = {frozenset(r) for r in records}
    assert len(keys) == 1, "excluded and generated records must share one schema"
    expected = {
        "example_id", "db_id", "difficulty", "question", "gold_sql", "prompt", "prompt_tokens",
        "output", "output_tokens", "truncated", "extracted_sql", "extraction_status", "parses",
        "exec_error_type", "exec_error_message", "pred_row_count", "gold_row_count",
        "gold_ordered", "correct", "correct_strict", "permutation_limit_hit",
        "ordered_mismatch_multiset_match", "error_type", "reward",
        "excluded",
        "exclusion_reason",
    }
    assert set(next(iter(keys))) == expected


def test_resume_after_crash(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    reference = run_eval(make_config(spider_dir, tmp_path / "reference"), FakeGenerator)

    crashing = FakeGenerator(crash_after=1)
    with pytest.raises(RuntimeError, match="simulated"):
        run_eval(cfg, lambda: crashing)
    partial = read_records(cfg.run_dir() / PREDICTIONS_FILE)
    assert len(partial) == 3  # the excluded example plus the first batch of two

    resumed = FakeGenerator()
    metrics = run_eval(cfg, lambda: resumed)
    assert len(resumed.generated) == len(OUTPUTS) - 2
    assert not set(resumed.generated) & set(crashing.generated)
    assert metrics == reference


def test_partial_last_line_is_dropped(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    run_eval(cfg, FakeGenerator)
    path = cfg.run_dir() / PREDICTIONS_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20], encoding="utf-8")

    resumed = FakeGenerator()
    metrics = run_eval(cfg, lambda: resumed)
    assert len(resumed.generated) == 1
    assert metrics["complete"] and metrics["n_records"] == len(MINI_DEV)


def test_corrupt_middle_line_raises(tmp_path: Path) -> None:
    path = tmp_path / PREDICTIONS_FILE
    path.write_text('{"a": 1}\nnot json\n{"b": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_records(path)


def test_finished_run_does_not_load_model(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    run_eval(cfg, FakeGenerator)

    def must_not_load() -> FakeGenerator:
        raise AssertionError("model loaded for a finished run")

    assert run_eval(cfg, must_not_load)["complete"]


def test_config_change_refuses_resume(spider_dir: Path, tmp_path: Path) -> None:
    run_eval(make_config(spider_dir, tmp_path / "results"), FakeGenerator)
    changed = make_config(spider_dir, tmp_path / "results", prompt__sample_rows=0)
    with pytest.raises(ValueError, match="differs"):
        run_eval(changed, FakeGenerator)


def test_path_change_allows_resume(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    run_eval(cfg, FakeGenerator)
    moved = make_config(
        spider_dir, tmp_path / "results", data={"spider_dir": str(spider_dir), "database_dir": str(spider_dir / "database"), "split": "dev"}
    )
    assert run_eval(moved, FakeGenerator)["complete"]


def test_limit_and_incomplete_metrics(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results", data={"spider_dir": str(spider_dir), "limit": 2})
    metrics = run_eval(cfg, FakeGenerator)
    assert metrics["complete"] and metrics["n_records"] == 2


def test_batches_are_longest_first(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    generator = FakeGenerator()
    run_eval(cfg, lambda: generator)
    records = by_question(read_records(cfg.run_dir() / PREDICTIONS_FILE))
    lengths = [records[q]["prompt_tokens"] for q in generator.generated]
    assert lengths == sorted(lengths, reverse=True)


def test_rescore_reproduces_metrics(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    original = run_eval(cfg, FakeGenerator)
    rescored = rescore(cfg.run_dir() / PREDICTIONS_FILE, cfg, tmp_path / "rescored")
    assert rescored == original
    assert read_records(tmp_path / "rescored" / PREDICTIONS_FILE) == read_records(
        cfg.run_dir() / PREDICTIONS_FILE
    )


def test_headline_reports_both_metrics(spider_dir: Path, tmp_path: Path) -> None:
    metrics = run_eval(make_config(spider_dir, tmp_path / "results"), FakeGenerator)
    lines = format_headline(metrics).splitlines()
    assert lines[0].split() == ["n", "exec", "acc", "strict"]
    assert lines[1].split() == ["overall", "6", "50.0%", "33.3%"]
    assert lines[2].split() == ["easy", "6", "50.0%", "33.3%"]
    assert lines[3].split() == ["medium", "0", "n/a", "n/a"]
    assert any(line.startswith("order-only mismatches") and line.endswith(": 1") for line in lines)
    assert "1 example(s) excluded" in lines[-1]


def test_gold_over_max_rows_is_excluded_not_scored(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results", execution={"timeout_s": 2.0, "max_rows": 3})
    generator = FakeGenerator()
    metrics = run_eval(cfg, lambda: generator)
    records = by_question(read_records(cfg.run_dir() / PREDICTIONS_FILE))
    for index in (1, 6):  # golds returning 4 rows
        record = records[MINI_DEV[index][0]]
        assert record["excluded"] and record["correct"] is None
        assert record["exclusion_reason"].startswith("gold too_many_rows")
        assert MINI_DEV[index][0] not in generator.generated
    assert metrics["n_excluded"] == 3  # the two over-limit golds plus the broken one


def test_run_stats_recorded(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    run_eval(cfg, FakeGenerator)
    stats = load_run_stats(cfg.run_dir() / RUN_STATS_FILE)
    assert stats is not None and len(stats["sessions"]) == 1
    session = stats["sessions"][0]
    expected_tokens = sum(len(text.split()) for text in OUTPUTS.values())
    assert session["n_generated"] == len(OUTPUTS)
    assert session["n_batches"] == 3  # 6 generated examples, batch size 2
    assert session["output_tokens"] == expected_tokens
    assert session["peak_gpu_memory_bytes"] == FAKE_PEAK, "reported per GPU, not summed"
    assert session["model_devices"] == ["cuda:0"] and session["n_model_gpus"] == 1
    assert session["generation_s"] >= 0 and session["wall_s"] >= session["generation_s"]
    assert session["wall_s"] >= session["model_load_s"] + session["scoring_s"]
    if session["generation_s"] > 0:
        assert session["tokens_per_s"] == pytest.approx(expected_tokens / session["generation_s"])
    assert session["wall_s_per_example"] == pytest.approx(session["wall_s"] / len(OUTPUTS))
    assert session["environment"]["sqlglot"] is not None
    assert "code_commit" in session and session["started_at"]
    assert stats["totals"]["n_sessions"] == 1 and stats["totals"]["n_generated"] == len(OUTPUTS)


def test_run_stats_not_in_metrics(spider_dir: Path, tmp_path: Path) -> None:
    metrics = run_eval(make_config(spider_dir, tmp_path / "results"), FakeGenerator)
    assert not {"generation_s", "tokens_per_s", "peak_gpu_memory_bytes"} & set(metrics)


def test_run_stats_survive_crash_and_accumulate_on_resume(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    with pytest.raises(RuntimeError, match="simulated"):
        run_eval(cfg, lambda: FakeGenerator(crash_after=1))
    crashed = load_run_stats(cfg.run_dir() / RUN_STATS_FILE)
    assert crashed is not None and crashed["sessions"][0]["n_generated"] == 2  # first batch saved

    run_eval(cfg, FakeGenerator)
    resumed = load_run_stats(cfg.run_dir() / RUN_STATS_FILE)
    assert resumed is not None and [s["n_generated"] for s in resumed["sessions"]] == [2, len(OUTPUTS) - 2]
    assert resumed["totals"]["n_generated"] == len(OUTPUTS)
    assert resumed["totals"]["n_sessions"] == 2


def test_finished_run_adds_no_session(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    run_eval(cfg, FakeGenerator)
    run_eval(cfg, FakeGenerator)
    stats = load_run_stats(cfg.run_dir() / RUN_STATS_FILE)
    assert stats is not None and len(stats["sessions"]) == 1


def test_healthy_run_sanity_ok(spider_dir: Path, tmp_path: Path) -> None:
    metrics = run_eval(make_config(spider_dir, tmp_path / "results"), FakeGenerator)
    sanity = metrics["sanity"]
    assert sanity["n_checked"] == len(OUTPUTS) and sanity["n_empty"] == sanity["n_repetitive"] == 0
    assert sanity["n_no_block"] == 1
    assert not sanity["degenerate"]


def test_degenerate_run_flagged_early_and_in_metrics(
    spider_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = make_config(
        spider_dir,
        tmp_path / "results",
        sanity={"max_empty_fraction": 0.05, "max_repetitive_fraction": 0.05,
                "max_no_block_fraction": 0.3, "early_check_examples": 2},
    )
    with caplog.at_level(logging.WARNING, logger="joinery.eval"):
        metrics = run_eval(cfg, lambda: FakeGenerator(garbage="!" * 400))
    assert sum("DEGENERATE OUTPUTS after 2 generations" in r.message for r in caplog.records) == 1
    sanity = metrics["sanity"]
    assert sanity["degenerate"] and sanity["n_repetitive"] == len(OUTPUTS)
    # The check is diagnostic: scores are what the garbage earns, nothing more or less.
    assert metrics["n_correct"] == 0 and metrics["error_types"] == {"no_block": len(OUTPUTS)}


def test_run_summary_has_all_sections(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    metrics = run_eval(cfg, FakeGenerator)
    records = read_records(cfg.run_dir() / PREDICTIONS_FILE)
    summary = format_run_summary(metrics, load_run_stats(cfg.run_dir() / RUN_STATS_FILE), records)
    for heading in ("=== accuracy ===", "=== error types ===", "=== timing and memory ===",
                    "=== output sanity ===", "=== 3 sample predictions ==="):
        assert heading in summary
    assert "peak GPU memory: cuda:0 3.00 GB, cuda:1 0.00 GB" in summary
    assert "model placed on: cuda:0 (1 GPU)" in summary
    assert "tokens/s" in summary and "s/example" in summary
    assert summary.count("--- dev_") == 3
    assert " CORRECT" in summary and "WRONG (" in summary
    assert "raw output:" in summary and "extracted SQL (" in summary
    assert "WARNING" not in summary


def test_run_summary_shows_degenerate_warning(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    metrics = run_eval(cfg, lambda: FakeGenerator(garbage=""))
    records = read_records(cfg.run_dir() / PREDICTIONS_FILE)
    summary = format_run_summary(metrics, None, records)
    assert "WARNING: DEGENERATE OUTPUTS" in summary
    assert "=== timing and memory ===" not in summary
    assert "<empty>" in summary


def test_pick_samples_prefers_correct_and_incorrect() -> None:
    def rec(i: int, correct: bool) -> dict[str, Any]:
        return {"example_id": f"dev_{i:05d}", "correct": correct, "excluded": False}

    only_wrong = [rec(i, False) for i in range(5)]
    assert [r["example_id"] for r in pick_samples(only_wrong)] == ["dev_00000", "dev_00001", "dev_00002"]
    mixed = [rec(0, False), rec(1, False), rec(2, True), rec(3, True), {**rec(4, True), "excluded": True}]
    picked = pick_samples(mixed)
    assert [r["correct"] for r in picked] == [True, False, False]
    assert pick_samples([]) == []


def test_run_stats_record_multi_gpu_placement(spider_dir: Path, tmp_path: Path) -> None:
    cfg = make_config(spider_dir, tmp_path / "results")
    run_eval(cfg, lambda: FakeGenerator(devices=["cuda:0", "cuda:1"]))
    stats = load_run_stats(cfg.run_dir() / RUN_STATS_FILE)
    assert stats is not None
    assert stats["sessions"][0]["n_model_gpus"] == 2
    assert stats["totals"]["model_devices"] == ["cuda:0", "cuda:1"]
    assert stats["totals"]["n_model_gpus"] == 2


def test_run_stats_totals_take_per_gpu_maximum() -> None:
    def session(peaks: dict[str, int], devices: list[str]) -> dict[str, Any]:
        base = {k: 0 for k in ("model_load_s", "prompt_build_s", "generation_s", "scoring_s", "wall_s",
                                "n_generated", "output_tokens")}
        n_gpus = sum(d.startswith("cuda") for d in devices)
        return {**base, "peak_gpu_memory_bytes": peaks, "model_devices": devices, "n_model_gpus": n_gpus}

    result = totals([session({"cuda:0": 5, "cuda:1": 1}, ["cuda:0"]), session({"cuda:0": 3, "cuda:1": 7}, ["cuda:0"])])
    assert result["peak_gpu_memory_bytes"] == {"cuda:0": 5, "cuda:1": 7}
    assert result["model_devices"] == ["cuda:0"] and result["n_model_gpus"] == 1
    assert totals([])["peak_gpu_memory_bytes"] == {} and totals([])["n_model_gpus"] == 0

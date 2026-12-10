"""Human-readable end-of-run summary: accuracy, errors, timing, memory, sanity and samples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from joinery.metrics import format_headline

Record = Mapping[str, Any]

_MAX_OUTPUT_CHARS = 1200


def pick_samples(records: Sequence[Record], n: int = 3) -> list[Record]:
    """Deterministically pick ``n`` scored records, including a correct and an incorrect one if any.

    Order: the first correct and the first incorrect record (by example id), then the remaining
    slots go to further incorrect records first, then correct ones.
    """
    scored = sorted((r for r in records if not r["excluded"]), key=lambda r: r["example_id"])
    correct = [r for r in scored if r["correct"]]
    incorrect = [r for r in scored if not r["correct"]]
    picked = correct[:1] + incorrect[:1]
    for record in incorrect[1:] + correct[1:]:
        if len(picked) >= n:
            break
        picked.append(record)
    return picked[:n]


def _indent(text: str) -> str:
    if len(text) > _MAX_OUTPUT_CHARS:
        text = text[:_MAX_OUTPUT_CHARS] + f"... [{len(text) - _MAX_OUTPUT_CHARS} more chars]"
    return "\n".join("    " + line for line in (text or "<empty>").splitlines() or ["<empty>"])


def format_sample(record: Record) -> str:
    """One prediction with its raw output, extracted SQL and outcome."""
    if record["correct"]:
        outcome = "CORRECT"
    else:
        outcome = f"WRONG ({record['error_type']})"
        if record["exec_error_message"]:
            outcome += f": {record['exec_error_message']}"
    return "\n".join(
        [
            f"--- {record['example_id']} [{record['difficulty']}, {record['db_id']}] {outcome}",
            f"question: {record['question']}",
            f"gold SQL: {record['gold_sql']}",
            "raw output:",
            _indent(record["output"] or ""),
            f"extracted SQL ({record['extraction_status']}): {record['extracted_sql']}",
        ]
    )


def format_gpu_memory(peaks: Mapping[str, int]) -> str:
    """Peak memory per GPU, e.g. ``cuda:0 3.10 GB, cuda:1 0.00 GB``, or ``n/a`` without a GPU."""
    if not peaks:
        return "n/a"
    return ", ".join(f"{gpu} {value / 2**30:.2f} GB" for gpu, value in peaks.items())


def format_timing(run_stats: Mapping[str, Any]) -> str:
    """Timing and memory lines from ``run_stats.json`` totals and its latest session."""
    totals = run_stats["totals"]
    lines = [
        f"sessions: {totals['n_sessions']}, examples generated: {totals['n_generated']}, "
        f"output tokens: {totals['output_tokens']}",
        f"generation time: {totals['generation_s']:.1f}s "
        f"({_per(totals['generation_s'], totals['n_generated'])} s/example, "
        f"{_rate(totals['output_tokens'], totals['generation_s'])} tokens/s)",
        f"wall time: {totals['wall_s']:.1f}s "
        f"({_per(totals['wall_s'], totals['n_generated'])} s/example incl. loading and scoring)",
        f"model placed on: {', '.join(totals['model_devices']) or 'n/a'} "
        f"({totals['n_model_gpus']} GPU{'s' if totals['n_model_gpus'] != 1 else ''})",
        f"peak GPU memory: {format_gpu_memory(totals['peak_gpu_memory_bytes'])}",
    ]
    return "\n".join(lines)


def _per(seconds: float, count: int) -> str:
    return f"{seconds / count:.2f}" if count else "n/a"


def _rate(count: int, seconds: float) -> str:
    return f"{count / seconds:.1f}" if seconds > 0 else "n/a"


def format_run_summary(
    metrics: Mapping[str, Any], run_stats: Mapping[str, Any] | None, records: Sequence[Record]
) -> str:
    """Accuracy table, error types, timing, memory, sanity flags and three sample predictions."""
    parts = ["=== accuracy ===", format_headline(metrics)]
    parts += ["=== error types ===", ", ".join(f"{k}: {v}" for k, v in metrics["error_types"].items())]
    if run_stats is not None:
        parts += ["=== timing and memory ===", format_timing(run_stats)]
    sanity = metrics["sanity"]
    parts.append("=== output sanity ===")
    if sanity["degenerate"]:
        parts.append("WARNING: DEGENERATE OUTPUTS. Check fp16 numerics before trusting these numbers.")
        parts += [f"  - {flag}" for flag in sanity["flags"]]
        parts += [f"  {kind}: {ids}" for kind, ids in sanity["example_ids"].items() if ids]
    else:
        parts.append(
            f"ok: {sanity['n_empty']} empty, {sanity['n_repetitive']} repetitive, "
            f"{sanity['n_no_block']} without a SQL block out of {sanity['n_checked']}"
        )
    samples = pick_samples(records)
    parts.append(f"=== {len(samples)} sample predictions ===")
    parts += [format_sample(r) for r in samples]
    return "\n".join(parts)

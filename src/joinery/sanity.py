"""Detection of degenerate generations.

fp16 inference on T4/P100 can overflow and produce garbage (empty strings, ``!!!!!!``, a phrase
repeated until the token limit) without raising any error. This module counts such outputs so
that a broken run is flagged instead of quietly reported as a low score. It never changes scoring.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from joinery.config import SanityConfig

# Repetition heuristics. Normal reasoning-plus-SQL answers sit far from both thresholds.
_MIN_WORDS = 30  # word-level check only applies to outputs at least this long
_MIN_UNIQUE_WORD_RATIO = 0.2  # fewer distinct words than this fraction = looping text
_MIN_CHARS = 50  # character-level check only applies to outputs at least this long
_MAX_DOMINANT_CHAR_FRACTION = 0.5  # one character making up more than this = "!!!!!" garbage
_MAX_LISTED_IDS = 5


def is_repetitive(text: str) -> bool:
    """True if ``text`` is mostly repeated words or mostly one repeated character."""
    words = text.split()
    if len(words) >= _MIN_WORDS and len(set(words)) / len(words) < _MIN_UNIQUE_WORD_RATIO:
        return True
    chars = [c for c in text if not c.isspace()]
    if len(chars) >= _MIN_CHARS:
        most_common = Counter(chars).most_common(1)[0][1]
        if most_common / len(chars) > _MAX_DOMINANT_CHAR_FRACTION:
            return True
    return False


def check_outputs(records: Sequence[Mapping[str, Any]], config: SanityConfig) -> dict[str, Any]:
    """Count empty, repetitive and block-less outputs among scored records and flag the run.

    Returns a JSON-serializable report. ``degenerate`` is True when any fraction exceeds its
    threshold, and ``flags`` explains which ones. ``example_ids`` lists a few offenders per kind
    for inspection.
    """
    scored = [r for r in records if not r["excluded"]]
    kinds: dict[str, list[str]] = {"empty": [], "repetitive": [], "no_block": []}
    for record in scored:
        output = record["output"] or ""
        if not output.strip():
            kinds["empty"].append(record["example_id"])
        elif is_repetitive(output):
            kinds["repetitive"].append(record["example_id"])
        if record["extraction_status"] == "no_block":
            kinds["no_block"].append(record["example_id"])

    n = len(scored)
    thresholds = {
        "empty": config.max_empty_fraction,
        "repetitive": config.max_repetitive_fraction,
        "no_block": config.max_no_block_fraction,
    }
    report: dict[str, Any] = {"n_checked": n}
    flags = []
    for kind, ids in kinds.items():
        fraction = len(ids) / n if n else 0.0
        report[f"n_{kind}"] = len(ids)
        report[f"{kind}_fraction"] = fraction
        if fraction > thresholds[kind]:
            flags.append(
                f"{len(ids)}/{n} outputs are {kind.replace('_', ' ')} "
                f"({fraction:.0%} > {thresholds[kind]:.0%} threshold)"
            )
    report["degenerate"] = bool(flags)
    report["flags"] = flags
    report["example_ids"] = {kind: sorted(ids)[:_MAX_LISTED_IDS] for kind, ids in kinds.items()}
    return report

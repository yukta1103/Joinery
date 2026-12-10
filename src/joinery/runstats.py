"""Timing and memory statistics of evaluation sessions, kept in ``run_stats.json``.

A run can span several Kaggle sessions. Each session that generates anything appends one entry,
and the file is rewritten after every batch, so a session killed by a timeout still leaves its
numbers. Timing never goes into ``metrics.json``, which must stay reproducible from predictions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RUN_STATS_FILE = "run_stats.json"


@dataclass
class SessionStats:
    """Accumulated measurements for one session (one process running the evaluation).

    ``generation_s`` covers only ``generator.generate`` calls (prefill plus decoding), so
    ``tokens_per_s`` is generated tokens over that time. ``wall_s`` runs from session start to the
    last save, including model loading, prompt building and scoring. ``model_devices`` lists where
    the weights were actually placed (``n_model_gpus`` counts the GPUs among them), and
    ``peak_gpu_memory_bytes`` holds ``torch.cuda.max_memory_allocated`` for every visible GPU.
    """

    started_at: str
    code_commit: str | None
    environment: dict[str, Any] = field(default_factory=dict)
    model_load_s: float = 0.0
    prompt_build_s: float = 0.0
    generation_s: float = 0.0
    scoring_s: float = 0.0
    wall_s: float = 0.0
    n_batches: int = 0
    n_generated: int = 0
    output_tokens: int = 0
    model_devices: list[str] = field(default_factory=list)
    n_model_gpus: int = 0
    peak_gpu_memory_bytes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(_derived(self.n_generated, self.output_tokens, self.generation_s, self.wall_s))
        return data


def _derived(n_generated: int, output_tokens: int, generation_s: float, wall_s: float) -> dict[str, Any]:
    return {
        "tokens_per_s": output_tokens / generation_s if generation_s > 0 else None,
        "generation_s_per_example": generation_s / n_generated if n_generated else None,
        "wall_s_per_example": wall_s / n_generated if n_generated else None,
    }


def load_sessions(path: Path) -> list[dict[str, Any]]:
    """Sessions recorded so far (empty if the file does not exist)."""
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["sessions"]


def totals(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Sums over sessions, the highest peak memory per GPU, and the derived rates."""
    summed = {
        key: sum(s[key] for s in sessions)
        for key in ("model_load_s", "prompt_build_s", "generation_s", "scoring_s", "wall_s", "n_generated", "output_tokens")
    }
    peaks: dict[str, int] = {}
    for session in sessions:
        for gpu, value in session["peak_gpu_memory_bytes"].items():
            peaks[gpu] = max(peaks.get(gpu, 0), value)
    result: dict[str, Any] = {"n_sessions": len(sessions), **summed}
    result["model_devices"] = sorted({d for s in sessions for d in s["model_devices"]})
    result["n_model_gpus"] = max((s["n_model_gpus"] for s in sessions), default=0)
    result["peak_gpu_memory_bytes"] = dict(sorted(peaks.items()))
    result.update(_derived(summed["n_generated"], summed["output_tokens"], summed["generation_s"], summed["wall_s"]))
    return result


def write_run_stats(path: Path, sessions: list[dict[str, Any]]) -> dict[str, Any]:
    """Write all sessions plus totals and return the written content."""
    content = {"sessions": sessions, "totals": totals(sessions)}
    path.write_text(json.dumps(content, indent=2, default=str), encoding="utf-8")
    return content


def load_run_stats(path: Path) -> dict[str, Any] | None:
    """The full ``run_stats.json`` content, or None if no session has generated anything."""
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

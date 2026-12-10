"""Model-agnostic generation interface used by the evaluation runner.

The runner depends only on this protocol, so it can be tested without a GPU or torch. The Hugging
Face implementation lives in :mod:`joinery.hf_generator`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from joinery.config import ModelConfig
from joinery.prompts import Message

DeviceMap = str | dict[str, int]


def resolve_device_map(config: ModelConfig) -> DeviceMap:
    """The ``device_map`` for ``from_pretrained``.

    ``single_gpu`` maps the whole model (the ``""`` module) to GPU 0; ``auto`` defers to accelerate.
    """
    return {"": 0} if config.device_map == "single_gpu" else "auto"


def placement_devices(hf_device_map: dict[str, int | str]) -> list[str]:
    """Distinct devices in a loaded model's ``hf_device_map``, e.g. ``["cuda:0"]``.

    Integer entries are GPU indices; strings such as ``"cpu"`` or ``"disk"`` are kept as they are.
    """
    devices = {f"cuda:{d}" if isinstance(d, int) else str(d) for d in hf_device_map.values()}
    return sorted(devices)


@dataclass(frozen=True)
class Generation:
    """One decoded completion.

    ``truncated`` is True when decoding stopped at the token limit instead of an end-of-sequence
    token.
    """

    text: str
    num_tokens: int
    truncated: bool


class Generator(Protocol):
    """What the evaluation runner needs from a model."""

    def render_prompt(self, messages: list[Message]) -> str:
        """Apply the chat template and return the text the model continues from."""
        ...

    def count_tokens(self, text: str) -> int:
        """Number of tokens in ``text``."""
        ...

    def generate(self, prompts: Sequence[str]) -> list[Generation]:
        """Greedily decode one completion per prompt, in order."""
        ...

    def describe(self) -> dict[str, Any]:
        """JSON-serializable description of the model and decoding settings, for the run record."""
        ...

    def model_devices(self) -> list[str]:
        """Devices the model's weights were actually placed on, e.g. ``["cuda:0"]``."""
        ...

    def peak_memory_per_gpu(self) -> dict[str, int]:
        """Peak memory allocated so far on each visible GPU, keyed ``"cuda:<i>"`` (empty without
        a GPU). Includes GPUs that hold no weights, so an unused card shows up as near zero."""
        ...

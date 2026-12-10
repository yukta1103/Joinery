from __future__ import annotations

import pytest

from joinery.config import ModelConfig
from joinery.generation import placement_devices, resolve_device_map


def test_single_gpu_is_the_default_and_pins_everything_to_gpu0() -> None:
    cfg = ModelConfig(name_or_path="m")
    assert cfg.device_map == "single_gpu"
    assert resolve_device_map(cfg) == {"": 0}


def test_auto_opt_in() -> None:
    assert resolve_device_map(ModelConfig(name_or_path="m", device_map="auto")) == "auto"


def test_invalid_device_map_rejected() -> None:
    with pytest.raises(ValueError, match="device_map"):
        ModelConfig(name_or_path="m", device_map="balanced")


@pytest.mark.parametrize(
    ("hf_device_map", "expected"),
    [
        ({"": 0}, ["cuda:0"]),
        ({"model.embed_tokens": 0, "model.layers.0": 0, "model.layers.1": 1, "lm_head": 1}, ["cuda:0", "cuda:1"]),
        ({"model": 0, "lm_head": "cpu"}, ["cpu", "cuda:0"]),
    ],
)
def test_placement_devices(hf_device_map: dict, expected: list[str]) -> None:
    assert placement_devices(hf_device_map) == expected

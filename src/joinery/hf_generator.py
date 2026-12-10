"""Batched greedy generation with Hugging Face transformers (fp16 or 4-bit on T4/P100)."""

from __future__ import annotations

import copy
import platform
from collections.abc import Sequence
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from joinery.config import GenerationConfig, ModelConfig
from joinery.generation import Generation, placement_devices, resolve_device_map
from joinery.prompts import Message

_DTYPES = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (all devices)."""
    transformers.set_seed(seed)


def decoding_config(
    model_default: transformers.GenerationConfig, config: GenerationConfig, pad_token_id: int
) -> transformers.GenerationConfig:
    """The model's default generation config with this run's settings forced on top.

    Sampling is turned off, and ``repetition_penalty`` comes from the run config. The Qwen2.5
    Instruct models ship a default penalty of 1.1, which would otherwise apply silently. The
    model's sampling parameters (temperature, top_p, top_k) stay in the config, but greedy
    decoding ignores them.
    """
    effective = copy.deepcopy(model_default)
    effective.update(
        do_sample=False,
        num_beams=1,
        repetition_penalty=config.repetition_penalty,
        max_new_tokens=config.max_new_tokens,
        pad_token_id=pad_token_id,
    )
    return effective


class HFGenerator:
    """Greedy, left-padded batched decoding with a causal LM.

    Decoding starts from the model's own generation config and overrides it with the run's
    settings (see :func:`decoding_config`). Both the model default and the effective config are
    recorded by :meth:`describe`.
    """

    def __init__(self, model_config: ModelConfig, generation_config: GenerationConfig) -> None:
        self._model_config = model_config
        self._generation_config = generation_config
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_config.name_or_path, revision=model_config.revision
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = _DTYPES[model_config.dtype]
        quantization = (
            BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
            if model_config.load_in_4bit
            else None
        )
        if model_config.device_map == "single_gpu" and not torch.cuda.is_available():
            raise RuntimeError("model.device_map=single_gpu needs a GPU, but CUDA is not available")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_config.name_or_path,
            revision=model_config.revision,
            torch_dtype=dtype,
            quantization_config=quantization,
            device_map=resolve_device_map(model_config),
        )
        self.model.eval()
        self._decoding = decoding_config(
            self.model.generation_config, generation_config, self.tokenizer.pad_token_id
        )
        eos = self._decoding.eos_token_id
        self._eos_ids = set(eos if isinstance(eos, list) else [eos])

    def render_prompt(self, messages: list[Message]) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)

    @torch.inference_mode()
    def generate(self, prompts: Sequence[str]) -> list[Generation]:
        batch = self.tokenizer(
            list(prompts), return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.model.device)
        output = self.model.generate(**batch, generation_config=self._decoding)
        new_tokens = output[:, batch["input_ids"].shape[1] :].tolist()
        results = []
        for ids in new_tokens:
            stop = next((i for i, token in enumerate(ids) if token in self._eos_ids), None)
            kept = ids if stop is None else ids[:stop]
            text = self.tokenizer.decode(kept, skip_special_tokens=True)
            results.append(Generation(text=text, num_tokens=len(kept), truncated=stop is None))
        return results

    def model_devices(self) -> list[str]:
        device_map = getattr(self.model, "hf_device_map", None)
        return placement_devices(device_map) if device_map else [str(self.model.device)]

    def peak_memory_per_gpu(self) -> dict[str, int]:
        if not torch.cuda.is_available():
            return {}
        return {f"cuda:{i}": torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())}

    def describe(self) -> dict[str, Any]:
        return {
            "model": self._model_config.name_or_path,
            "revision": self._model_config.revision,
            "commit_hash": getattr(self.model.config, "_commit_hash", None),
            "dtype": self._model_config.dtype,
            "load_in_4bit": self._model_config.load_in_4bit,
            "device_map": self._model_config.device_map,
            "model_devices": self.model_devices(),
            "batch_size": self._generation_config.batch_size,
            "do_sample": self._decoding.do_sample,
            "repetition_penalty": self._decoding.repetition_penalty,
            "max_new_tokens": self._decoding.max_new_tokens,
            "model_default_generation_config": self.model.generation_config.to_diff_dict(),
            "effective_generation_config": self._decoding.to_dict(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }

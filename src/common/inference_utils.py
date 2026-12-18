"""Shared inference utilities for Track A (Whisper), Track B (ArTST), benchmarks, and demo.

Frozen contract per docs/PHASE2_PLAN.md (§2.2):
- DecodingSpec & parse_decoding_mode: single canonical decoding-mode parser
- cast_model_inputs: casts floating tensors to model dtype while keeping attention_mask/ints long
- get_normalizer: returns the single ArabicTextNormalizer.normalize bound to configs/data_config.yaml
- Transcriber: uniform Protocol implemented by both Whisper and ArTST inference wrappers
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from src.common.io_utils import load_yaml_config
from src.common.text_normalizer import ArabicNormalizerConfig, ArabicTextNormalizer

PathLike = str | Path

_BEAM_MODE_RE = re.compile(r"^beam_([0-9]+)$")

_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


@dataclass(frozen=True)
class DecodingSpec:
    """Canonical decoding specification returned by :func:`parse_decoding_mode`."""

    name: str
    num_beams: int


class Transcriber(Protocol):
    """Uniform inference protocol shared by Track A (Whisper) and Track B (ArTST)."""

    model_name: str

    def transcribe_batch(
        self,
        arrays: Sequence[np.ndarray],
        sampling_rate: int = 16000,
        decoding_mode: str = "greedy",
        num_beams: int = 5,
        num_return_sequences: int = 1,
        return_confidence: bool = False,
        repetition_guard: bool | None = None,
    ) -> list[dict[str, Any]]: ...


def parse_decoding_mode(decoding_mode: str, num_beams: int = 5) -> DecodingSpec:
    """Parse and canonicalize a decoding mode string.

    Rules (§2.2):
    - ``"greedy"`` -> ``DecodingSpec("greedy", 1)``
    - ``"beam"`` -> ``DecodingSpec(f"beam_{num_beams}", num_beams)`` (requires ``num_beams >= 2``)
    - ``"beam_<k>"`` -> ``DecodingSpec("beam_<k>", k)`` (requires ``k >= 2``; ``k`` overrides
      the ``num_beams`` argument)
    - ``"beam_1"`` or any unknown string -> raises ``ValueError``.
    """
    if not isinstance(decoding_mode, str):
        raise TypeError(f"decoding_mode must be a string, got {type(decoding_mode).__name__}")

    mode = decoding_mode.strip().lower()
    if mode == "greedy":
        return DecodingSpec(name="greedy", num_beams=1)

    if mode == "beam":
        if isinstance(num_beams, bool) or not isinstance(num_beams, int) or num_beams < 2:
            raise ValueError(f"Beam search requires integer num_beams >= 2, got {num_beams!r}")
        return DecodingSpec(name=f"beam_{num_beams}", num_beams=num_beams)

    match = _BEAM_MODE_RE.match(mode)
    if match:
        k = int(match.group(1))
        if k < 2:
            raise ValueError(f"Beam width in {decoding_mode!r} must be >= 2, got {k}")
        return DecodingSpec(name=f"beam_{k}", num_beams=k)

    raise ValueError(
        f"Unsupported decoding_mode {decoding_mode!r}. "
        "Expected 'greedy', 'beam', or 'beam_<k>' with k >= 2."
    )


def _resolve_dtype(dtype: torch.dtype | str | None) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"Unsupported dtype {dtype!r}. Expected one of {sorted(_DTYPE_ALIASES)}.")
    return _DTYPE_ALIASES[key]


def cast_model_inputs(
    batch: Mapping[str, Any],
    device: torch.device | str,
    dtype: torch.dtype | str | None,
) -> dict[str, Any]:
    """Move model inputs to ``device`` with safe dtypes.

    - Floating-point tensors (e.g. ``input_features``, ``input_values``) are cast to ``dtype``.
    - ``attention_mask`` and any integer tensors are kept as ``torch.long``.
    """
    resolved_dtype = _resolve_dtype(dtype)
    casted: dict[str, Any] = {}

    for key, value in batch.items():
        if not isinstance(value, torch.Tensor):
            casted[key] = value
            continue

        if key == "attention_mask":
            casted[key] = value.to(device=device, dtype=torch.long)
        elif value.is_floating_point():
            if resolved_dtype is not None:
                casted[key] = value.to(device=device, dtype=resolved_dtype)
            else:
                casted[key] = value.to(device=device)
        elif value.dtype == torch.bool:
            casted[key] = value.to(device=device)
        else:
            # Integer tensors stay torch.long
            casted[key] = value.to(device=device, dtype=torch.long)

    return casted


def get_normalizer(data_config_path: PathLike = "configs/data_config.yaml") -> Callable[[str], str]:
    """Return the locked Arabic text normalizer callable bound to ``data_config.yaml``."""
    cfg = load_yaml_config(data_config_path)
    norm_cfg = ArabicNormalizerConfig.from_dict(cfg.get("text_normalization"))
    return ArabicTextNormalizer(norm_cfg).normalize

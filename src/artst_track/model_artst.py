"""Track B (Paper 2: ArTST / SpeechT5ForSpeechToText) model, processor, transform, and collator.

Implements docs/PHASE2_PLAN.md (§5.1 & §7.1):
- Hardware-aware config loading with locked effective batch size = 32 (D4)
- Model-card processor loading: SpeechT5Tokenizer -> SpeechT5Processor(..., tokenizer=tokenizer)
- SpeechT5ForSpeechToText setup: freeze_feature_encoder(), default dropout/layerdrop/SpecAugment
  kept ON and logged, unconditional config.use_cache=False for training
- tokenizer_coverage_report (unk_char_rate, top_unk_chars, roundtrip_exact_rate)
- Batched make_artst_transform with `"audio" not in batch` passthrough guard (for group_by_length)
- SpeechT5ASRCollator with mandatory padding=True, return_attention_mask=True (torch.long),
  and label padding masked to -100 without stripping any leading token
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    SpeechT5ForSpeechToText,
    SpeechT5Processor,
    SpeechT5Tokenizer,
)

from src.common.io_utils import load_yaml_config

logger = logging.getLogger(__name__)

PathLike = str | Path

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}

_RUN_TRAINING_OVERRIDE_KEYS: tuple[str, ...] = (
    "num_train_epochs",
    "eval_steps",
    "save_steps",
    "seed",
    "augmentation",
    "learning_rate",
    "per_device_train_batch_size",
    "per_device_eval_batch_size",
    "gradient_accumulation_steps",
    "gradient_checkpointing",
    "warmup_ratio",
    "weight_decay",
    "early_stopping_patience",
    "early_stopping_threshold",
    "eval_subset",
    "bf16",
    "tf32",
)


def detect_hardware_profile() -> str:
    """Auto-detect Colab GPU profile: 'a100' on A100, else 'l4'."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0).upper()
        if "A100" in name:
            return "a100"
        if "L4" in name:
            return "l4"
    return "l4"


def load_artst_config(
    path: PathLike = "configs/artst_config.yaml",
    run_name: str | None = None,
    hardware: str | None = None,
) -> dict[str, Any]:
    """Load and merge ArTST config: defaults <- hardware_profile <- run overrides.

    Asserts ``per_device_train_batch_size * gradient_accumulation_steps == 32`` (locked D4).
    """
    raw_cfg = load_yaml_config(path)
    cfg: dict[str, Any] = copy.deepcopy(raw_cfg)

    profiles = cfg.get("hardware_profiles", {})
    hw = (hardware or detect_hardware_profile()).strip().lower()
    if profiles and hw not in profiles:
        hw = "l4" if "l4" in profiles else next(iter(profiles))

    training = cfg.setdefault("training", {})
    if hw in profiles:
        training.update(profiles[hw])
    cfg["hardware_profile"] = hw

    if run_name is not None:
        runs = cfg.get("runs", [])
        matches = [r for r in runs if r.get("run_name") == run_name]
        if not matches:
            known = [r.get("run_name") for r in runs]
            raise ValueError(f"Unknown ArTST run_name {run_name!r}. Known runs: {known}")
        run_cfg = copy.deepcopy(matches[0])
        cfg["run"] = run_cfg
        for key in _RUN_TRAINING_OVERRIDE_KEYS:
            if key in run_cfg:
                training[key] = run_cfg[key]

    bs = int(training["per_device_train_batch_size"])
    accum = int(training["gradient_accumulation_steps"])
    effective_bs = bs * accum
    assert effective_bs == 32, (
        f"Effective batch size must be 32 (locked D4), got {bs} * {accum} = {effective_bs}"
    )

    return cfg


def load_tokenizer_and_processor(
    pretrained_id: PathLike = "MBZUAI/artst_asr",
    cache_dir: str | None = None,
) -> tuple[SpeechT5Tokenizer, SpeechT5Processor]:
    """Load ArTST tokenizer and processor following the MBZUAI/artst_asr model-card pattern."""
    kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir

    id_str = str(pretrained_id)
    tokenizer = SpeechT5Tokenizer.from_pretrained(id_str, **kwargs)
    processor = SpeechT5Processor.from_pretrained(id_str, tokenizer=tokenizer, **kwargs)
    return tokenizer, processor


def apply_artst_model_settings(
    model: SpeechT5ForSpeechToText,
    *,
    freeze_feature_encoder: bool = True,
) -> SpeechT5ForSpeechToText:
    """Apply frozen Phase 2 Track B settings to an instantiated SpeechT5ForSpeechToText model."""
    if freeze_feature_encoder:
        model.freeze_feature_encoder()

    # Keep SpeechT5 default dropout, layerdrop, and SpecAugment ON; log values (§5.1)
    logger.info(
        "ArTST regularization settings: freeze_feature_encoder=%s, hidden_dropout=%s, "
        "attention_dropout=%s, encoder_layerdrop=%s, decoder_layerdrop=%s, "
        "apply_spec_augment=%s, mask_time_prob=%s, mask_time_length=%s",
        freeze_feature_encoder,
        getattr(model.config, "hidden_dropout", None),
        getattr(model.config, "attention_dropout", None),
        getattr(model.config, "encoder_layerdrop", None),
        getattr(model.config, "decoder_layerdrop", None),
        getattr(model.config, "apply_spec_augment", None),
        getattr(model.config, "mask_time_prob", None),
        getattr(model.config, "mask_time_length", None),
    )

    # UNCONDITIONAL training invariant (§5.1): disable KV cache during training
    model.config.use_cache = False
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = True

    return model


def _resolve_torch_dtype(dtype: torch.dtype | str | None) -> torch.dtype | None:
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}. Expected one of {sorted(_DTYPE_MAP)}.")
    return _DTYPE_MAP[key]


def load_model(
    pretrained_id: PathLike = "MBZUAI/artst_asr",
    *,
    freeze_feature_encoder: bool = True,
    cache_dir: str | None = None,
    dtype: torch.dtype | str | None = None,
) -> SpeechT5ForSpeechToText:
    """Load ``SpeechT5ForSpeechToText`` and apply Track B training settings."""
    kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir
    resolved_dtype = _resolve_torch_dtype(dtype)
    if resolved_dtype is not None:
        kwargs["torch_dtype"] = resolved_dtype

    model = SpeechT5ForSpeechToText.from_pretrained(str(pretrained_id), **kwargs)
    return apply_artst_model_settings(
        model,
        freeze_feature_encoder=freeze_feature_encoder,
    )


def tokenizer_coverage_report(tokenizer: Any, texts: Sequence[str]) -> dict[str, Any]:
    """Compute `<unk>` character rate and round-trip exactness for a character tokenizer (§5.1).

    Gate G3 targets: ``unk_char_rate < 0.5`` (%), ``roundtrip_exact_rate >= 99.5`` (%).
    """
    unk_id = getattr(tokenizer, "unk_token_id", None)
    unk_counts: Counter[str] = Counter()
    total_chars = 0
    total_unk_chars = 0
    exact_matches = 0
    n_texts = 0

    for raw in texts:
        text = "" if raw is None else str(raw).strip()
        if not text:
            continue
        n_texts += 1

        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
        if decoded == text:
            exact_matches += 1

        for ch in text:
            if ch.isspace():
                continue
            total_chars += 1
            ch_ids = tokenizer.encode(ch, add_special_tokens=False)
            if not ch_ids or (unk_id is not None and unk_id in ch_ids):
                total_unk_chars += 1
                unk_counts[ch] += 1

    unk_char_rate = (total_unk_chars / total_chars * 100.0) if total_chars > 0 else 0.0
    roundtrip_exact_rate = (exact_matches / n_texts * 100.0) if n_texts > 0 else 100.0

    return {
        "n_texts": n_texts,
        "total_chars": total_chars,
        "unk_chars": total_unk_chars,
        "unk_char_rate": round(unk_char_rate, 4),
        "top_unk_chars": unk_counts.most_common(20),
        "roundtrip_exact_rate": round(roundtrip_exact_rate, 4),
    }


@dataclass
class SpeechT5ASRCollator:
    """Pad raw waveforms with mandatory attention_mask (torch.long) and mask label pad to -100."""

    processor: Any

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        # Ensure attention_mask is explicitly torch.long (§5.1)
        attention_mask = batch["attention_mask"].to(dtype=torch.long)

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch["attention_mask"].ne(1), -100)

        # Do NOT strip any leading token (SpeechT5 adds only trailing </s>) and do NOT build
        # decoder_input_ids (SpeechT5ForSpeechToText.forward shifts labels right internally).
        return {
            "input_values": batch["input_values"],
            "attention_mask": attention_mask,
            "labels": labels,
        }


def make_artst_transform(
    processor: Any,
    augmentor: Callable[[np.ndarray], np.ndarray] | None,
) -> Callable[[dict[str, list[Any]]], dict[str, list[Any]]]:
    """Create a batched ``datasets.with_transform`` function for ArTST training/eval.

    - Passthrough guard: ``if "audio" not in batch: return batch`` (mandatory so
      ``group_by_length`` / ``LengthGroupedSampler`` can read ``input_length``).
    - Applies ``augmentor`` ONLY when provided (train split only; val/test pass ``None``).
    """

    def transform(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        if "audio" not in batch:
            return batch

        audios = batch["audio"]
        texts = batch["reference_norm"]
        input_values_list: list[Any] = []
        labels_list: list[list[int]] = []

        for audio_item, ref_norm in zip(audios, texts):
            raw_arr = audio_item["array"] if isinstance(audio_item, Mapping) else audio_item
            arr = np.asarray(raw_arr, dtype=np.float32)
            if augmentor is not None:
                arr = augmentor(arr)

            audio_out = processor(audio=arr, sampling_rate=16000)
            input_values_list.append(audio_out.input_values[0])

            label_out = processor(text_target=str(ref_norm))
            labels_list.append(list(label_out.input_ids))

        return {
            "input_values": input_values_list,
            "labels": labels_list,
        }

    return transform

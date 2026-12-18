"""Track A (Paper 1: N-Shot Whisper) model, processor, transform, and collator utilities.

Implements docs/PHASE2_PLAN.md (§4.1 & §7.1):
- Hardware-aware config loading with locked effective batch size = 32 (D4)
- Arabic WhisperProcessor prefix setup (no timestamps)
- WhisperForConditionalGeneration setup: frozen conv stem (conv1, conv2, embed_positions),
  dropout + SpecAugment regularization, unconditional config.use_cache=False for training,
  generation_config (language="arabic", task="transcribe", forced_decoder_ids=None, use_cache=True),
  stock suppress_tokens preserved when finetuned=False, begin_suppress_tokens NEVER cleared
- Batched datasets.with_transform helper with `"audio" not in batch` passthrough guard
- WhisperDataCollator masking padding tokens to -100 and stripping leading SOT token
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.common.inference_utils import DecodingSpec, parse_decoding_mode
from src.common.io_utils import load_yaml_config

PathLike = str | Path

DEFAULT_SPEC_AUGMENT: dict[str, Any] = {
    "apply_spec_augment": True,
    "mask_time_prob": 0.05,
    "mask_time_length": 10,
    "mask_time_min_masks": 2,
    "mask_feature_prob": 0.05,
    "mask_feature_length": 10,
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


def load_whisper_config(
    path: PathLike = "configs/whisper_config.yaml",
    run_name: str | None = None,
    hardware: str | None = None,
) -> dict[str, Any]:
    """Load and merge Whisper config: defaults <- hardware_profile <- run overrides.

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
        schedule = cfg.get("n_shot_schedule", [])
        matches = [r for r in schedule if r.get("run_name") == run_name]
        if not matches:
            known = [r.get("run_name") for r in schedule]
            raise ValueError(f"Unknown Whisper run_name {run_name!r}. Known runs: {known}")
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


def load_processor(
    pretrained_id: PathLike = "openai/whisper-small",
    cache_dir: str | None = None,
) -> WhisperProcessor:
    """Load WhisperProcessor configured for Arabic transcription without timestamps."""
    kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir
    processor = WhisperProcessor.from_pretrained(str(pretrained_id), **kwargs)
    processor.tokenizer.set_prefix_tokens(
        language="arabic",
        task="transcribe",
        predict_timestamps=False,
    )
    return processor


def freeze_whisper_conv_stem(model: WhisperForConditionalGeneration) -> None:
    """Freeze encoder.conv1, encoder.conv2, and encoder.embed_positions only."""
    encoder = model.model.encoder
    for module in (encoder.conv1, encoder.conv2, encoder.embed_positions):
        for param in module.parameters():
            param.requires_grad = False


def apply_whisper_model_settings(
    model: WhisperForConditionalGeneration,
    *,
    freeze_conv_stem: bool = True,
    dropout: float = 0.1,
    spec_augment: Mapping[str, Any] | None = None,
    gradient_checkpointing: bool = False,
    finetuned: bool = True,
) -> WhisperForConditionalGeneration:
    """Apply frozen Phase 2 Track A settings to an instantiated Whisper model."""
    model.config.dropout = float(dropout)

    spec_cfg = dict(DEFAULT_SPEC_AUGMENT)
    if spec_augment is not None:
        spec_cfg.update(spec_augment)
    model.config.apply_spec_augment = bool(spec_cfg.get("apply_spec_augment", True))
    for attr in (
        "mask_time_prob",
        "mask_time_length",
        "mask_time_min_masks",
        "mask_feature_prob",
        "mask_feature_length",
    ):
        if attr in spec_cfg:
            setattr(model.config, attr, spec_cfg[attr])

    if freeze_conv_stem:
        freeze_whisper_conv_stem(model)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    # UNCONDITIONAL training / generation_config invariants (§4.1)
    model.config.use_cache = False
    if hasattr(model.config, "forced_decoder_ids"):
        model.config.forced_decoder_ids = None

    gen_cfg = model.generation_config
    gen_cfg.language = "arabic"
    gen_cfg.task = "transcribe"
    gen_cfg.forced_decoder_ids = None
    gen_cfg.use_cache = True

    if finetuned:
        gen_cfg.suppress_tokens = []
    # When finetuned=False (zero-shot whisper_small_0h), preserve stock suppress_tokens.
    # NEVER clear gen_cfg.begin_suppress_tokens in any case.

    return model


def load_model(
    pretrained_id: PathLike = "openai/whisper-small",
    *,
    freeze_conv_stem: bool = True,
    dropout: float = 0.1,
    spec_augment: Mapping[str, Any] | None = None,
    gradient_checkpointing: bool = False,
    cache_dir: str | None = None,
    finetuned: bool = True,
) -> WhisperForConditionalGeneration:
    """Load WhisperForConditionalGeneration and apply Track A regularization and config rules."""
    kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir
    model = WhisperForConditionalGeneration.from_pretrained(str(pretrained_id), **kwargs)
    return apply_whisper_model_settings(
        model,
        freeze_conv_stem=freeze_conv_stem,
        dropout=dropout,
        spec_augment=spec_augment,
        gradient_checkpointing=gradient_checkpointing,
        finetuned=finetuned,
    )


def configure_generation(
    model: WhisperForConditionalGeneration,
    *,
    decoding_mode: str = "greedy",
    num_beams: int = 5,
    max_new_tokens: int = 440,
    finetuned: bool = True,
) -> DecodingSpec:
    """Configure Whisper generation_config via ``parse_decoding_mode`` (§4.1)."""
    spec = parse_decoding_mode(decoding_mode, num_beams=num_beams)
    gen_cfg = model.generation_config
    gen_cfg.language = "arabic"
    gen_cfg.task = "transcribe"
    gen_cfg.forced_decoder_ids = None
    gen_cfg.use_cache = True
    gen_cfg.num_beams = spec.num_beams
    gen_cfg.max_length = None
    gen_cfg.max_new_tokens = int(max_new_tokens)

    if finetuned:
        gen_cfg.suppress_tokens = []
    # Keep stock suppress_tokens when finetuned=False; NEVER clear begin_suppress_tokens.
    return spec


@dataclass
class WhisperDataCollator:
    """Pad mel features & labels, mask pad tokens to -100, and strip leading SOT token."""

    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch["attention_mask"].ne(1), -100)

        # Strip leading <|startoftranscript|> if present on every sequence; model shifts right.
        if (
            labels.ndim == 2
            and labels.size(1) > 0
            and bool((labels[:, 0] == self.decoder_start_token_id).all().item())
        ):
            labels = labels[:, 1:]

        return {
            "input_features": batch["input_features"],
            "labels": labels,
        }


def make_whisper_transform(
    processor: Any,
    augmentor: Callable[[np.ndarray], np.ndarray] | None,
    max_label_tokens: int = 200,
) -> Callable[[dict[str, list[Any]]], dict[str, list[Any]]]:
    """Create a batched ``datasets.with_transform`` function for Whisper training/eval.

    - Passthrough guard: if ``"audio"`` is not in ``batch``, returns ``batch`` untouched so
      metadata/length column accesses work cleanly.
    - Applies ``augmentor`` ONLY when provided (training split only; val/test pass ``None``).
    - Tokenizes ``reference_norm`` and asserts length <= ``max_label_tokens``.
    """

    def transform(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        if "audio" not in batch:
            return batch

        audios = batch["audio"]
        texts = batch["reference_norm"]
        input_features_list: list[Any] = []
        labels_list: list[list[int]] = []

        for audio_item, ref_norm in zip(audios, texts):
            raw_arr = audio_item["array"] if isinstance(audio_item, Mapping) else audio_item
            arr = np.asarray(raw_arr, dtype=np.float32)
            if augmentor is not None:
                arr = augmentor(arr)

            feats = processor.feature_extractor(arr, sampling_rate=16000).input_features[0]
            label_ids = list(processor.tokenizer(str(ref_norm)).input_ids)
            if len(label_ids) > max_label_tokens:
                raise ValueError(
                    f"Tokenized label length {len(label_ids)} exceeds max_label_tokens="
                    f"{max_label_tokens} for text {ref_norm!r}"
                )

            input_features_list.append(feats)
            labels_list.append(label_ids)

        return {
            "input_features": input_features_list,
            "labels": labels_list,
        }

    return transform

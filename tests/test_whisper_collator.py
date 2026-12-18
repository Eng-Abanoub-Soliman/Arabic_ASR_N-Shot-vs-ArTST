"""Unit tests for WhisperDataCollator, make_whisper_transform, and frozen-stem gradient flow."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

from src.whisper_track.model_whisper import (
    WhisperDataCollator,
    apply_whisper_model_settings,
    load_model,
    make_whisper_transform,
)
from src.whisper_track.train_whisper import _Step1EncoderGradProbe

SOT_ID = 50258
AR_ID = 50272
TRANSCRIBE_ID = 50359
NO_TIMESTAMPS_ID = 50363
EOT_ID = 50257


class _StubFeatureExtractor:
    def __call__(self, array: np.ndarray, sampling_rate: int = 16000):
        # Return deterministic (1, 80, 3000) float32 mel-like array
        val = float(np.mean(array)) if array.size else 0.0
        feats = np.full((1, 80, 3000), val, dtype=np.float32)
        return SimpleNamespace(input_features=feats)

    def pad(self, features: list[dict], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        stacked = torch.stack([torch.as_tensor(f["input_features"], dtype=torch.float32) for f in features])
        return {"input_features": stacked}


class _StubTokenizer:
    def __init__(self, pad_token_id: int = EOT_ID) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, text: str):
        body = [100 + (idx % 50) for idx, _ in enumerate(text.split())]
        ids = [SOT_ID, AR_ID, TRANSCRIBE_ID, NO_TIMESTAMPS_ID, *body, EOT_ID]
        return SimpleNamespace(input_ids=ids)

    def pad(self, features: list[dict], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        seqs = [list(f["input_ids"]) for f in features]
        max_len = max(len(s) for s in seqs)
        input_ids = []
        attn_mask = []
        for s in seqs:
            pad_n = max_len - len(s)
            input_ids.append(s + [self.pad_token_id] * pad_n)
            attn_mask.append([1] * len(s) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }


class _StubProcessor:
    def __init__(self) -> None:
        self.feature_extractor = _StubFeatureExtractor()
        self.tokenizer = _StubTokenizer()


def test_whisper_collator_masks_padding_and_strips_sot():
    processor = _StubProcessor()
    collator = WhisperDataCollator(processor=processor, decoder_start_token_id=SOT_ID)

    # Ragged label lengths: 7 vs 10 tokens (3 padding positions total)
    seq_short = [SOT_ID, AR_ID, TRANSCRIBE_ID, NO_TIMESTAMPS_ID, 10, 11, EOT_ID]
    seq_long = [SOT_ID, AR_ID, TRANSCRIBE_ID, NO_TIMESTAMPS_ID, 20, 21, 22, 23, 24, EOT_ID]

    features = [
        {"input_features": np.zeros((80, 3000), dtype=np.float32), "labels": seq_short},
        {"input_features": np.ones((80, 3000), dtype=np.float32), "labels": seq_long},
    ]

    batch = collator(features)
    assert set(batch.keys()) == {"input_features", "labels"}
    assert "decoder_input_ids" not in batch
    assert batch["input_features"].shape == (2, 80, 3000)

    labels = batch["labels"]
    # Leading SOT stripped -> length 10 - 1 = 9
    assert labels.shape == (2, 9)
    assert int((labels == -100).sum().item()) == 3
    assert bool((labels[:, 0] != SOT_ID).all().item())
    assert labels[0, 0].item() == AR_ID

    # Last non-pad token in every row must be <|endoftext|>
    for row in labels:
        non_pad = row[row != -100]
        assert non_pad[-1].item() == EOT_ID


def test_make_whisper_transform_passthrough_and_batch_shape():
    processor = _StubProcessor()
    aug_calls = 0

    def _aug(arr: np.ndarray) -> np.ndarray:
        nonlocal aug_calls
        aug_calls += 1
        return arr + 1.0

    tf_train = make_whisper_transform(processor, augmentor=_aug, max_label_tokens=200)
    tf_eval = make_whisper_transform(processor, augmentor=None, max_label_tokens=200)

    # 1. Passthrough guard: batch without "audio" returned untouched
    meta_batch = {"input_length": [16000, 32000], "sample_id": ["s1", "s2"]}
    assert tf_train(meta_batch) is meta_batch

    # 2. Batched dict input -> equal-length lists
    audio_batch = {
        "audio": [
            {"array": np.zeros(1600, dtype=np.float32), "sampling_rate": 16000},
            {"array": np.zeros(1600, dtype=np.float32), "sampling_rate": 16000},
        ],
        "reference_norm": ["ذهب الولد", "الذكاء الاصطناعي يغير العالم"],
    }
    out_train = tf_train(audio_batch)
    assert set(out_train.keys()) == {"input_features", "labels"}
    assert len(out_train["input_features"]) == 2
    assert len(out_train["labels"]) == 2
    assert aug_calls == 2
    assert float(out_train["input_features"][0][0, 0]) == pytest.approx(1.0)

    out_eval = tf_eval(audio_batch)
    assert float(out_eval["input_features"][0][0, 0]) == pytest.approx(0.0)

    # 3. Exceeding max_label_tokens raises ValueError
    tf_tiny = make_whisper_transform(processor, augmentor=None, max_label_tokens=4)
    with pytest.raises(ValueError, match="max_label_tokens"):
        tf_tiny(audio_batch)


def _tiny_whisper_model() -> WhisperForConditionalGeneration:
    cfg = WhisperConfig(
        vocab_size=128,
        num_mel_bins=80,
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_source_positions=1500,
        max_target_positions=64,
        decoder_start_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    model = WhisperForConditionalGeneration(cfg)
    model.generation_config.suppress_tokens = [10, 11]
    model.generation_config.begin_suppress_tokens = [2, 3]
    return model


def test_whisper_frozen_conv_stem_and_encoder_grad_flow_use_reentrant_false():
    """Fast CPU verification of B1: frozen conv stem + non-reentrant checkpointing -> enc0 grad > 0."""
    torch.manual_seed(42)
    model = apply_whisper_model_settings(
        _tiny_whisper_model(),
        freeze_conv_stem=True,
        dropout=0.1,
        gradient_checkpointing=True,
        finetuned=True,
    )
    model.train()

    input_features = torch.randn(2, 80, 3000, dtype=torch.float32)
    labels = torch.tensor([[5, 6, 7, 2], [8, 9, 2, -100]], dtype=torch.long)

    outputs = model(input_features=input_features, labels=labels)
    outputs.loss.backward()

    # Frozen stem gets NO gradients
    assert model.model.encoder.conv1.weight.grad is None
    assert model.model.encoder.conv2.weight.grad is None
    assert model.model.encoder.embed_positions.weight.grad is None

    # Encoder layer 0 and decoder layer 0 MUST receive non-zero gradients
    enc0_grad = model.model.encoder.layers[0].self_attn.q_proj.weight.grad
    dec0_grad = model.model.decoder.layers[0].self_attn.q_proj.weight.grad
    assert enc0_grad is not None and float(enc0_grad.abs().sum().item()) > 0.0
    assert dec0_grad is not None and float(dec0_grad.abs().sum().item()) > 0.0


def test_step1_encoder_grad_probe_captures_first_backward_and_closes_cleanly():
    """Direct test of _Step1EncoderGradProbe: captures step-1 norm, keeps it on step 2, closes cleanly."""
    torch.manual_seed(42)
    model = apply_whisper_model_settings(
        _tiny_whisper_model(),
        freeze_conv_stem=True,
        dropout=0.1,
        gradient_checkpointing=True,
        finetuned=True,
    )
    model.train()

    probe = _Step1EncoderGradProbe(model)
    assert probe.grad_norm_step1 is None
    assert probe._handle is not None

    try:
        # Backward #1 captures step-1 grad norm without removing handle mid-hook
        feats1 = torch.randn(2, 80, 3000, dtype=torch.float32)
        labels1 = torch.tensor([[5, 6, 7, 2], [8, 9, 2, -100]], dtype=torch.long)
        model(input_features=feats1, labels=labels1).loss.backward()

        first_norm = probe.grad_norm_step1
        assert first_norm is not None and first_norm > 0.0
        assert probe._handle is not None  # removed in close(), not inside _hook

        # Backward #2 must NOT overwrite step-1 grad norm
        model.zero_grad()
        feats2 = torch.randn(2, 80, 3000, dtype=torch.float32) * 5.0
        model(input_features=feats2, labels=labels1).loss.backward()
        assert probe.grad_norm_step1 == first_norm
    finally:
        probe.close()

    assert probe._handle is None


@pytest.mark.slow
def test_real_whisper_small_gradient_flow_with_checkpointing():
    """Slow test (§4.1 6c): real openai/whisper-small with use_reentrant=False."""
    try:
        model = load_model(
            "openai/whisper-small",
            freeze_conv_stem=True,
            dropout=0.1,
            gradient_checkpointing=True,
            finetuned=True,
        )
    except OSError as exc:
        pytest.skip(f"openai/whisper-small unavailable offline: {exc}")

    model.train()
    input_features = torch.randn(2, 80, 3000, dtype=torch.float32)
    labels = torch.tensor([[50272, 50359, 50363, 100, 50257], [50272, 50359, 50363, 101, -100]])

    out = model(input_features=input_features, labels=labels)
    out.loss.backward()

    assert model.model.encoder.conv1.weight.grad is None
    enc0_grad = model.model.encoder.layers[0].self_attn.q_proj.weight.grad
    dec0_grad = model.model.decoder.layers[0].self_attn.q_proj.weight.grad
    assert enc0_grad is not None and float(enc0_grad.abs().sum().item()) > 0.0
    assert dec0_grad is not None and float(dec0_grad.abs().sum().item()) > 0.0

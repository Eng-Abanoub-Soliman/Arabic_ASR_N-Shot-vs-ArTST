"""Unit tests for SpeechT5ASRCollator, make_artst_transform, tokenizer coverage, and padding invariance."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import SpeechT5Config, SpeechT5ForSpeechToText

from src.artst_track.model_artst import (
    SpeechT5ASRCollator,
    apply_artst_model_settings,
    load_tokenizer_and_processor,
    make_artst_transform,
    tokenizer_coverage_report,
)

PAD_ID = 1
EOS_ID = 2
UNK_ID = 3


class _StubFeatureExtractor:
    def pad(
        self,
        features: list[dict],
        padding: bool = True,
        return_attention_mask: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert padding is True
        assert return_attention_mask is True
        seqs = [np.asarray(f["input_values"], dtype=np.float32) for f in features]
        max_len = max(len(s) for s in seqs)
        vals = np.zeros((len(seqs), max_len), dtype=np.float32)
        mask = np.zeros((len(seqs), max_len), dtype=np.int32)
        for i, s in enumerate(seqs):
            vals[i, : len(s)] = s
            mask[i, : len(s)] = 1
        return {
            "input_values": torch.from_numpy(vals),
            "attention_mask": torch.from_numpy(mask),
        }


class _StubCharTokenizer:
    """Reversible Arabic character-level tokenizer mirroring SentencePiece char vocab."""

    def __init__(self, chars: set[str]) -> None:
        self.pad_token_id = PAD_ID
        self.eos_token_id = EOS_ID
        self.unk_token_id = UNK_ID
        self.c2i: dict[str, int] = {ch: idx + 10 for idx, ch in enumerate(sorted(chars))}
        self.i2c: dict[int, str] = {i: ch for ch, i in self.c2i.items()}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.c2i.get(ch, UNK_ID) for ch in text]
        return [*ids, EOS_ID] if add_special_tokens else ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        special = {PAD_ID, EOS_ID, -100}
        chars = []
        for idx in ids:
            if skip_special_tokens and idx in special:
                continue
            chars.append(self.i2c.get(idx, "<unk>"))
        return "".join(chars)

    def pad(self, features: list[dict], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        seqs = [list(f["input_ids"]) for f in features]
        max_len = max(len(s) for s in seqs)
        ids = [s + [PAD_ID] * (max_len - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


class _StubProcessor:
    def __init__(self, tokenizer: _StubCharTokenizer) -> None:
        self.feature_extractor = _StubFeatureExtractor()
        self.tokenizer = tokenizer

    def __call__(self, *, audio=None, text_target=None, sampling_rate: int = 16000):
        if audio is not None:
            return SimpleNamespace(input_values=[np.asarray(audio, dtype=np.float32)])
        if text_target is not None:
            return SimpleNamespace(input_ids=self.tokenizer.encode(str(text_target)))
        raise ValueError("Expected audio or text_target")


def test_speecht5_asr_collator_pads_audio_mask_long_and_masks_labels():
    tok = _StubCharTokenizer(set("مرحبا اهلا"))
    proc = _StubProcessor(tok)
    collator = SpeechT5ASRCollator(processor=proc)

    features = [
        {"input_values": np.ones(400, dtype=np.float32), "labels": [10, 11, EOS_ID]},
        {"input_values": np.ones(640, dtype=np.float32), "labels": [10, 11, 12, 13, 14, EOS_ID]},
    ]
    batch = collator(features)

    assert set(batch.keys()) == {"input_values", "attention_mask", "labels"}
    assert "decoder_input_ids" not in batch
    assert batch["input_values"].shape == (2, 640)
    assert batch["attention_mask"].shape == (2, 640)
    assert batch["attention_mask"].dtype == torch.long
    assert int(batch["attention_mask"][0, :400].sum().item()) == 400
    assert int(batch["attention_mask"][0, 400:].sum().item()) == 0
    assert int(batch["attention_mask"][1].sum().item()) == 640

    labels = batch["labels"]
    # 3 padding positions on row 0; leading token NOT stripped
    assert labels.shape == (2, 6)
    assert int((labels == -100).sum().item()) == 3
    assert labels[0, 0].item() == 10
    assert labels[0, 2].item() == EOS_ID
    assert labels[1, -1].item() == EOS_ID


def test_make_artst_transform_passthrough_and_batch_contract():
    tok = _StubCharTokenizer(set("ذهب الولد الي المدرسة "))
    proc = _StubProcessor(tok)

    aug_calls = 0

    def _aug(arr: np.ndarray) -> np.ndarray:
        nonlocal aug_calls
        aug_calls += 1
        return arr + 0.5

    tf_train = make_artst_transform(proc, augmentor=_aug)
    tf_eval = make_artst_transform(proc, augmentor=None)

    # 1. Passthrough guard (mandatory for group_by_length reading input_length)
    len_batch = {"input_length": [16000, 32000]}
    assert tf_train(len_batch) is len_batch

    # 2. Batched dict in/out
    audio_batch = {
        "audio": [
            {"array": np.zeros(800, dtype=np.float32), "sampling_rate": 16000},
            {"array": np.zeros(1200, dtype=np.float32), "sampling_rate": 16000},
        ],
        "reference_norm": ["ذهب الولد", "ذهب الولد الي المدرسة"],
    }
    out_train = tf_train(audio_batch)
    assert set(out_train.keys()) == {"input_values", "labels"}
    assert len(out_train["input_values"]) == 2
    assert len(out_train["labels"]) == 2
    assert aug_calls == 2
    assert float(out_train["input_values"][0][0]) == pytest.approx(0.5)

    out_eval = tf_eval(audio_batch)
    assert float(out_eval["input_values"][0][0]) == pytest.approx(0.0)


def test_tokenizer_coverage_report_200_train_sentences():
    df = pd.read_csv("results/manifests/cv18_train_full.csv").head(200)
    texts = df["reference_norm"].astype(str).tolist()
    vocab_chars = set("".join(texts))
    tok = _StubCharTokenizer(vocab_chars)

    rep = tokenizer_coverage_report(tok, texts)
    assert rep["n_texts"] == 200
    assert rep["unk_char_rate"] == 0.0
    assert rep["roundtrip_exact_rate"] == 100.0
    assert rep["top_unk_chars"] == []

    # Verify unknown chars are counted accurately
    rep_unk = tokenizer_coverage_report(tok, ["مرحبا €€"])
    assert rep_unk["unk_chars"] == 2
    assert rep_unk["top_unk_chars"][0] == ("€", 2)
    assert rep_unk["roundtrip_exact_rate"] == 0.0


def _tiny_speecht5_model(feat_extract_norm: str = "layer") -> SpeechT5ForSpeechToText:
    cfg = SpeechT5Config(
        vocab_size=64,
        hidden_size=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        conv_dim=(16, 16),
        conv_stride=(5, 2),
        conv_kernel=(10, 3),
        feat_extract_norm=feat_extract_norm,
        max_text_positions=450,
        use_cache=True,
    )
    return SpeechT5ForSpeechToText(cfg)


def test_speecht5_padding_invariance_with_attention_mask():
    """§5.1 item 5: single clip vs zero-padded in batch WITH attention_mask -> max_abs_diff < 1e-3."""
    torch.manual_seed(42)
    model = _tiny_speecht5_model(feat_extract_norm="layer")
    model.eval()

    clip_a = torch.randn(1, 2000, dtype=torch.float32)
    clip_b = torch.randn(1, 3600, dtype=torch.float32)
    dec_ids = torch.tensor([[2, 10, 11, 12]], dtype=torch.long)

    with torch.no_grad():
        logits_single = model(
            input_values=clip_a,
            attention_mask=torch.ones((1, 2000), dtype=torch.long),
            decoder_input_ids=dec_ids,
        ).logits

        padded_vals = torch.zeros((2, 3600), dtype=torch.float32)
        padded_vals[0, :2000] = clip_a[0]
        padded_vals[1, :3600] = clip_b[0]

        padded_mask = torch.zeros((2, 3600), dtype=torch.long)
        padded_mask[0, :2000] = 1
        padded_mask[1, :3600] = 1

        logits_batched = model(
            input_values=padded_vals,
            attention_mask=padded_mask,
            decoder_input_ids=dec_ids.repeat(2, 1),
        ).logits

    max_abs_diff = float((logits_single[0] - logits_batched[0]).abs().max().item())
    assert max_abs_diff < 1e-3, f"Padding invariance failed: max_abs_diff={max_abs_diff}"


def test_artst_freeze_feature_encoder_and_use_cache_false():
    torch.manual_seed(42)
    model = apply_artst_model_settings(_tiny_speecht5_model(), freeze_feature_encoder=True)
    assert model.config.use_cache is False

    # CNN feature encoder frozen; encoder transformer layers trainable
    for p in model.speecht5.encoder.prenet.feature_encoder.parameters():
        assert p.requires_grad is False

    model.train()
    vals = torch.randn(2, 2000, dtype=torch.float32)
    mask = torch.ones((2, 2000), dtype=torch.long)
    labels = torch.tensor([[10, 11, 2], [12, 2, -100]], dtype=torch.long)
    out = model(input_values=vals, attention_mask=mask, labels=labels)
    out.loss.backward()

    for p in model.speecht5.encoder.prenet.feature_encoder.parameters():
        assert p.grad is None
    enc0_grad = model.speecht5.encoder.wrapped_encoder.layers[0].attention.q_proj.weight.grad
    assert enc0_grad is not None and float(enc0_grad.abs().sum().item()) > 0.0


@pytest.mark.slow
def test_real_artst_tokenizer_coverage_gate():
    """Slow G3 gate: real MBZUAI/artst_asr tokenizer on 200 normalized train sentences."""
    try:
        tok, _ = load_tokenizer_and_processor("MBZUAI/artst_asr")
    except OSError as exc:
        pytest.skip(f"MBZUAI/artst_asr unavailable offline: {exc}")

    df = pd.read_csv("results/manifests/cv18_train_full.csv").head(200)
    rep = tokenizer_coverage_report(tok, df["reference_norm"].astype(str).tolist())
    assert rep["unk_char_rate"] < 0.5
    assert rep["roundtrip_exact_rate"] >= 99.5

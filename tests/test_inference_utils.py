"""Unit tests for src/common/inference_utils.py (CPU / no-GPU)."""

from __future__ import annotations

import pytest
import torch
import yaml

from src.common.inference_utils import (
    DecodingSpec,
    cast_model_inputs,
    get_normalizer,
    parse_decoding_mode,
)


def test_parse_decoding_mode_all_valid_forms():
    assert parse_decoding_mode("greedy") == DecodingSpec(name="greedy", num_beams=1)
    assert parse_decoding_mode("greedy", num_beams=10) == DecodingSpec(name="greedy", num_beams=1)
    assert parse_decoding_mode("beam") == DecodingSpec(name="beam_5", num_beams=5)
    assert parse_decoding_mode("beam", num_beams=7) == DecodingSpec(name="beam_7", num_beams=7)
    assert parse_decoding_mode("beam_5") == DecodingSpec(name="beam_5", num_beams=5)
    assert parse_decoding_mode("beam_10") == DecodingSpec(name="beam_10", num_beams=10)
    assert parse_decoding_mode("  BEAM_3 ") == DecodingSpec(name="beam_3", num_beams=3)


def test_parse_decoding_mode_explicit_k_overrides_num_beams():
    spec = parse_decoding_mode("beam_10", num_beams=5)
    assert spec == DecodingSpec(name="beam_10", num_beams=10)


@pytest.mark.parametrize(
    "bad_mode,num_beams",
    [
        ("beam_1", 5),
        ("beam_0", 5),
        ("beam_-3", 5),
        ("beam_abc", 5),
        ("beam_", 5),
        ("sampling", 5),
        ("", 5),
        ("beam", 1),
        ("beam", 0),
        ("beam", False),
    ],
)
def test_parse_decoding_mode_invalid_raises(bad_mode, num_beams):
    with pytest.raises(ValueError):
        parse_decoding_mode(bad_mode, num_beams=num_beams)


def test_cast_model_inputs_casts_floats_and_keeps_attention_mask_long():
    batch = {
        "input_features": torch.randn(2, 80, 10, dtype=torch.float32),
        "input_values": torch.randn(2, 160, dtype=torch.float32),
        "attention_mask": torch.ones(2, 160, dtype=torch.int32),
        "decoder_input_ids": torch.tensor([[1, 2], [1, 3]], dtype=torch.int32),
    }

    out = cast_model_inputs(batch, device="cpu", dtype=torch.bfloat16)
    assert out["input_features"].dtype == torch.bfloat16
    assert out["input_values"].dtype == torch.bfloat16
    assert out["attention_mask"].dtype == torch.long
    assert out["decoder_input_ids"].dtype == torch.long

    # Also test string dtype alias and float attention_mask edge case
    out_str = cast_model_inputs(
        {"input_values": torch.randn(1, 10), "attention_mask": torch.ones(1, 10, dtype=torch.float32)},
        device="cpu",
        dtype="fp16",
    )
    assert out_str["input_values"].dtype == torch.float16
    assert out_str["attention_mask"].dtype == torch.long


def test_get_normalizer_respects_yaml_config(tmp_path):
    default_norm = get_normalizer("configs/data_config.yaml")
    assert default_norm("الجامعة") == "الجامعة"

    cfg_path = tmp_path / "data_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"text_normalization": {"normalize_teh_marbuta": True}}),
        encoding="utf-8",
    )
    custom_norm = get_normalizer(cfg_path)
    assert custom_norm("الجامعة") == "الجامعه"

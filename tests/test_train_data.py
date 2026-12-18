"""Unit tests for src/common/train_data.py (val_mini, input_length, WorkerSeededAugmentor)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch.utils.data
from datasets import Dataset

from src.common import train_data
from src.common.audio_utils import AudioAugmentorConfig
from src.common.train_data import (
    WorkerSeededAugmentor,
    build_val_mini_manifest,
    load_train_dataset,
    load_val_dataset,
)


def test_val_mini_subset_deterministic_and_zero_speaker_overlap(tmp_path):
    out_a = tmp_path / "val_mini_a.csv"
    out_b = tmp_path / "val_mini_b.csv"

    mini_a = build_val_mini_manifest(
        val_csv="results/manifests/cv18_val.csv",
        out_csv=out_a,
        n_clips=1000,
        seed=42,
    )
    mini_b = build_val_mini_manifest(
        val_csv="results/manifests/cv18_val.csv",
        out_csv=out_b,
        n_clips=1000,
        seed=42,
    )

    val_df = pd.read_csv("results/manifests/cv18_val.csv")
    train_df = pd.read_csv("results/manifests/cv18_train_full.csv")

    assert len(mini_a) == 1000
    assert mini_a["sample_id"].tolist() == mini_b["sample_id"].tolist()
    assert mini_a["hf_index"].is_monotonic_increasing
    assert set(mini_a["sample_id"]).issubset(set(val_df["sample_id"]))

    mini_speakers = set(mini_a["client_id"].dropna()) - {"unknown"}
    train_speakers = set(train_df["client_id"].dropna()) - {"unknown"}
    assert len(mini_speakers & train_speakers) == 0


def test_load_train_dataset_adds_int64_input_length(monkeypatch):
    durations = [1.25, 3.5, 4.1234]
    fake_ds = Dataset.from_dict(
        {
            "sample_id": ["s1", "s2", "s3"],
            "duration_sec": durations,
            "reference_norm": ["مرحبا", "اهلا", "شكرا"],
        }
    )

    monkeypatch.setattr(train_data, "load_cv18_from_manifest", lambda *a, **kw: fake_ds)

    ds = load_train_dataset("results/manifests/cv18_train_1h.csv")
    assert "input_length" in ds.column_names
    assert ds.features["input_length"].dtype == "int64"
    expected = [int(d * 16000) for d in durations]
    assert ds["input_length"] == expected


def test_worker_seeded_augmentor_isolated_deterministic_and_single_init(monkeypatch):
    # Force noise + gain on every call for crisp stream comparison
    cfg = AudioAugmentorConfig(
        enabled_for_train=True,
        apply_prob=1.0,
        speed_perturb_prob=0.0,
        noise_prob=1.0,
        gain_prob=1.0,
    )
    wav = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0))
    aug_w0_a = WorkerSeededAugmentor(config=cfg, base_seed=42)
    out_w0_call1 = aug_w0_a(wav)
    out_w0_call2 = aug_w0_a(wav)
    assert aug_w0_a._init_count == 1
    assert not np.allclose(out_w0_call1, out_w0_call2)

    # Re-instantiating with same worker id reproduces exact stream
    aug_w0_b = WorkerSeededAugmentor(config=cfg, base_seed=42)
    assert np.allclose(out_w0_call1, aug_w0_b(wav))
    assert np.allclose(out_w0_call2, aug_w0_b(wav))
    assert aug_w0_b._init_count == 1

    # Different worker id produces a different stream
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=1))
    aug_w1 = WorkerSeededAugmentor(config=cfg, base_seed=42)
    out_w1_call1 = aug_w1(wav)
    assert aug_w1._init_count == 1
    assert not np.allclose(out_w0_call1, out_w1_call1)


def test_load_val_dataset_rejects_invalid_subset():
    with pytest.raises(ValueError, match="subset"):
        load_val_dataset("invalid")  # type: ignore[arg-type]

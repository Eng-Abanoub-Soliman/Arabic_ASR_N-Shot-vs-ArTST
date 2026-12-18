"""Fast CPU unit tests for app/gradio_demo.py (Wave 3 & Gate G6)."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from app import gradio_demo
from app.gradio_demo import (
    ARTST_BASE_ID,
    WHISPER_BASE_ID,
    DemoConfig,
    ModelCache,
    _load_audio_input,
    build_default_demo_config,
    build_demo,
    run_both,
    run_both_detailed,
)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    sf.write(str(path), samples, sr)
    return path


def test_build_default_demo_config_fallback_and_overrides(tmp_path: Path):
    # Missing Drive root -> clean fallback to pretrained base HF IDs, repetition_guard=True
    cfg = build_default_demo_config(drive_root=tmp_path / "nonexistent_drive")
    assert cfg.whisper_variants == {"0h (zero-shot)": WHISPER_BASE_ID}
    assert cfg.artst_variants == {"0-shot": ARTST_BASE_ID}
    assert cfg.default_whisper == "0h (zero-shot)"
    assert cfg.default_artst == "0-shot"
    assert cfg.repetition_guard is True

    # Explicit checkpoint overrides populate Full variants
    cfg_ov = build_default_demo_config(
        whisper_ckpt="/custom/whisper_full",
        artst_ckpt="/custom/artst_full",
        drive_root=tmp_path / "nonexistent_drive",
    )
    assert cfg_ov.whisper_variants["Full"] == "/custom/whisper_full"
    assert cfg_ov.artst_variants["Full"] == "/custom/artst_full"
    assert cfg_ov.default_whisper == "Full"
    assert cfg_ov.default_artst == "Full"


def test_build_demo_constructs_gradio_blocks_with_mocks(tmp_path: Path):
    # Populate optional metrics CSV and sample clip directory
    metrics_csv = tmp_path / "all_metrics.csv"
    pd.DataFrame(
        [
            {
                "model_name": "whisper_small_full",
                "family": "whisper",
                "train_hours": 32.396,
                "test_key": "test_1_cv18",
                "decoding_mode": "greedy",
                "wer": 18.5,
                "cer": 7.2,
            }
        ]
    ).to_csv(metrics_csv, index=False)

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    _write_wav(samples_dir / "sample1.wav", np.sin(np.linspace(0, 100, 16000)).astype(np.float32))

    cfg = DemoConfig(
        whisper_variants={"0h (zero-shot)": WHISPER_BASE_ID, "Full": "/mock/whisper"},
        artst_variants={"0-shot": ARTST_BASE_ID, "Full": "/mock/artst"},
        default_whisper="Full",
        default_artst="Full",
        device="cpu",
        metrics_csv=str(metrics_csv),
        sample_clips_dir=str(samples_dir),
    )
    demo = build_demo(cfg, mock=True)
    assert isinstance(demo, gr.Blocks)
    demo.close()


def test_run_both_valid_audio_greedy_and_beam_toggle(tmp_path: Path):
    # 16 kHz stereo audio (tests stereo->mono conversion without triggering scipy.signal resampler)
    t = np.linspace(0.0, 1.5, 24000, dtype=np.float32)
    stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.cos(2 * np.pi * 440 * t)], axis=1)
    wav_path = _write_wav(tmp_path / "clip_16khz_stereo.wav", stereo, sr=16000)

    cfg = DemoConfig(device="cpu", repetition_guard=True)
    cache = ModelCache(cfg, mock=True)

    # Greedy mode
    res_g = run_both_detailed(
        str(wav_path),
        "greedy",
        5,
        "0h (zero-shot)",
        "0-shot",
        cache=cache,
    )
    assert res_g["whisper_raw"] != ""
    assert res_g["whisper_norm"] != ""
    assert res_g["whisper_alts"] == ""
    assert res_g["artst_raw"] != ""
    assert res_g["artst_alts"] == ""
    assert "greedy" in res_g["status_msg"]
    assert len(res_g["latency_df"]) == 2
    assert list(res_g["latency_df"]["Decoding"]) == ["greedy", "greedy"]

    # Beam mode with num_beams=5 -> alternatives populated
    res_b = run_both_detailed(
        str(wav_path),
        "beam",
        5,
        "0h (zero-shot)",
        "0-shot",
        cache=cache,
    )
    assert "beam_5" in res_b["status_msg"]
    assert "1." in res_b["whisper_alts"]
    assert "1." in res_b["artst_alts"]
    assert list(res_b["latency_df"]["Decoding"]) == ["beam_5", "beam_5"]

    # §6.2 4-tuple wrapper
    w_txt, a_txt, status, lat_df = run_both(
        str(wav_path),
        "greedy",
        5,
        "0h (zero-shot)",
        "0-shot",
        cache=cache,
    )
    assert w_txt == res_g["whisper_raw"]
    assert a_txt == res_g["artst_raw"]
    assert isinstance(status, str)
    assert len(lat_df) == 2


def test_load_audio_input_scales_int16_pcm_and_resamples(monkeypatch: pytest.MonkeyPatch):
    # Verify int16 Gradio numpy tuple (sr, array) is scaled to [-1.0, 1.0]
    pcm = np.array([0, 16384, -16384, 32767] * 1000, dtype=np.int16)
    wav, dur, warnings_list = _load_audio_input((16000, pcm), max_audio_sec=30.0)
    assert wav is not None
    assert wav.dtype == np.float32
    assert float(np.max(np.abs(wav))) <= 1.0
    assert float(np.max(np.abs(wav))) > 0.99
    assert dur == pytest.approx(4000 / 16000.0)
    assert warnings_list == []

    # Verify non-16kHz input delegates to load_and_resample (monkeypatched to avoid scipy.signal)
    seen_sr: list[int] = []

    def _fake_load(audio_in, target_sr=16000, mono=True):
        _arr, sr_in = audio_in
        seen_sr.append(sr_in)
        return np.ones(target_sr, dtype=np.float32) * 0.25, target_sr

    monkeypatch.setattr(gradio_demo, "load_and_resample", _fake_load)
    wav_8k, dur_8k, _ = _load_audio_input((8000, np.ones(8000, dtype=np.int16) * 8000), max_audio_sec=30.0)
    assert seen_sr == [8000]
    assert wav_8k is not None and dur_8k == pytest.approx(1.0)


def test_run_both_edge_cases_empty_short_silent_long_and_model_error(tmp_path: Path):
    cfg = DemoConfig(device="cpu", max_audio_sec=30.0)
    cache = ModelCache(cfg, mock=True)

    # 1. None & empty path
    for bad_audio in (None, "", str(tmp_path / "does_not_exist.wav")):
        w, a, status, lat = run_both(bad_audio, "greedy", 5, "0h (zero-shot)", "0-shot", cache=cache)
        assert w == "" and a == "" and lat.empty
        assert status != ""

    # 2. Ultra-short (< 0.1s)
    short_wav = _write_wav(tmp_path / "short.wav", np.ones(400, dtype=np.float32) * 0.2, sr=16000)
    w, a, status, lat = run_both(str(short_wav), "greedy", 5, "0h (zero-shot)", "0-shot", cache=cache)
    assert w == "" and a == "" and lat.empty
    assert "too short" in status.lower()

    # 3. Silent clip -> warns, does not crash
    silent_wav = _write_wav(tmp_path / "silent.wav", np.zeros(16000, dtype=np.float32), sr=16000)
    w, a, status, lat = run_both(str(silent_wav), "greedy", 5, "0h (zero-shot)", "0-shot", cache=cache)
    assert "silent" in status.lower()
    assert len(lat) == 2

    # 4. >30s clip -> warns + truncates to 30s
    long_wav = _write_wav(
        tmp_path / "long_32s.wav",
        (0.1 * np.ones(16000 * 32, dtype=np.float32)),
        sr=16000,
    )
    w, a, status, lat = run_both(str(long_wav), "greedy", 5, "0h (zero-shot)", "0-shot", cache=cache)
    assert "truncated" in status.lower()
    assert "30.00s" in status
    assert len(lat) == 2

    # 5. Per-model exception isolation: Whisper fails, ArTST still succeeds
    class _BrokenWhisper:
        model_name = "whisper_broken"

        def transcribe_batch(self, *args, **kwargs):
            raise RuntimeError("simulated CUDA OOM")

    class _WorkingArTST:
        model_name = "artst_ok"

        def transcribe_batch(self, arrays, **kwargs):
            return [
                {
                    "text": "نجح النموذج الثاني",
                    "normalized_text": "نجح النموذج الثاني",
                    "latency_sec": 0.05,
                    "model": self.model_name,
                    "alternatives": [],
                }
                for _ in arrays
            ]

    loader_guard_seen: dict[str, bool] = {}

    def _w_loader(**kw):
        loader_guard_seen["whisper"] = bool(kw["repetition_guard"])
        return _BrokenWhisper()

    def _a_loader(**kw):
        loader_guard_seen["artst"] = bool(kw["repetition_guard"])
        return _WorkingArTST()

    err_cache = ModelCache(
        cfg,
        mock=False,
        whisper_loader=_w_loader,
        artst_loader=_a_loader,
    )
    ok_wav = _write_wav(tmp_path / "ok.wav", (0.2 * np.ones(16000, dtype=np.float32)), sr=16000)
    w_txt, a_txt, status, lat = run_both(
        str(ok_wav), "greedy", 5, "0h (zero-shot)", "0-shot", cache=err_cache
    )
    assert "Error" in w_txt
    assert a_txt == "نجح النموذج الثاني"
    assert "failed" in status.lower()
    assert loader_guard_seen == {"whisper": True, "artst": False}

"""Fast CPU unit tests for the decoupled FastAPI backend (api/)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from api.config import ApiSettings
from api.main import create_app


def _make_wav_bytes(duration_sec: float = 1.0, sr: int = 16000) -> bytes:
    """Generate a deterministic 16 kHz mono PCM16 WAV clip in memory."""
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_client(**overrides) -> TestClient:
    settings = ApiSettings(
        mock_mode=True,
        device="cpu",
        drive_root="nonexistent_drive_for_test",
        **overrides,
    )
    return TestClient(create_app(settings))


def test_health_and_config_endpoints():
    client = _make_client()

    health_res = client.get("/health")
    assert health_res.status_code == 200
    health = health_res.json()
    assert health["status"] == "ok"
    assert health["mock"] is True
    assert health["device"] == "cpu"
    assert "0h (zero-shot)" in health["whisper_variants"]
    assert "0-shot" in health["artst_variants"]

    cfg_res = client.get("/api/v1/config")
    assert cfg_res.status_code == 200
    cfg = cfg_res.json()
    assert cfg["default_whisper"] == "0h (zero-shot)"
    assert cfg["default_artst"] == "0-shot"
    assert cfg["default_repetition_guard"] is True
    assert cfg["max_audio_sec"] == 30.0
    assert cfg["max_upload_mb"] == 25


def test_benchmarks_endpoint_returns_valid_json_rows():
    client = _make_client()
    res = client.get("/api/v1/benchmarks")
    assert res.status_code == 200
    payload = res.json()
    assert len(payload["rows"]) == 64
    assert "model_name" in payload["columns"]
    assert "wer" in payload["columns"]
    # Confirm no NaN/Inf slipped through JSON serialization.
    for row in payload["rows"]:
        for val in row.values():
            if isinstance(val, float):
                assert math.isfinite(val)


def test_transcribe_greedy_and_beam_modes():
    client = _make_client()
    wav_bytes = _make_wav_bytes()

    # Greedy mode: alternatives must be empty, both Arabic outputs populated.
    res_g = client.post(
        "/api/v1/transcribe",
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
        data={
            "decoding_mode": "greedy",
            "num_beams": "5",
            "whisper_variant": "0h (zero-shot)",
            "artst_variant": "0-shot",
            "repetition_guard": "true",
        },
    )
    assert res_g.status_code == 200
    body_g = res_g.json()
    assert body_g["whisper"]["raw"] != ""
    assert body_g["whisper"]["normalized"] != ""
    assert body_g["whisper"]["alternatives"] == []
    assert body_g["artst"]["raw"] != ""
    assert body_g["artst"]["alternatives"] == []
    assert len(body_g["latency_rows"]) == 2
    assert [r["decoding"] for r in body_g["latency_rows"]] == ["greedy", "greedy"]
    assert "greedy" in body_g["status_msg"]

    # Beam mode with num_beams=5: top-3 beam alternatives returned cleanly without "1. " prefix.
    res_b = client.post(
        "/api/v1/transcribe",
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
        data={
            "decoding_mode": "beam",
            "num_beams": "5",
            "whisper_variant": "0h (zero-shot)",
            "artst_variant": "0-shot",
            "repetition_guard": "false",
        },
    )
    assert res_b.status_code == 200
    body_b = res_b.json()
    assert len(body_b["whisper"]["alternatives"]) == 3
    assert not body_b["whisper"]["alternatives"][0].startswith("1. ")
    assert len(body_b["artst"]["alternatives"]) == 3
    assert [r["decoding"] for r in body_b["latency_rows"]] == ["beam_5", "beam_5"]


def test_transcribe_validation_guards():
    client = _make_client()

    # Empty upload -> 400
    res_empty = client.post(
        "/api/v1/transcribe",
        files={"audio": ("empty.wav", b"", "audio/wav")},
    )
    assert res_empty.status_code == 400

    # Non-audio payload spoofed with .wav extension -> 415 (magic byte check)
    png_header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfake"
    res_bad = client.post(
        "/api/v1/transcribe",
        files={"audio": ("fake.wav", png_header, "audio/wav")},
    )
    assert res_bad.status_code == 415

    # Invalid decoding mode -> 400
    wav_bytes = _make_wav_bytes()
    res_dec = client.post(
        "/api/v1/transcribe",
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
        data={"decoding_mode": "beam", "num_beams": "1"},
    )
    assert res_dec.status_code == 400

    # Oversized upload -> 413 (override app.state.max_upload_bytes directly for fast test)
    client.app.state.max_upload_bytes = 128
    res_big = client.post(
        "/api/v1/transcribe",
        files={"audio": ("big.wav", wav_bytes, "audio/wav")},
    )
    assert res_big.status_code == 413


def test_transcribe_rejects_unknown_variant_name():
    client = _make_client()
    wav_bytes = _make_wav_bytes()
    res = client.post(
        "/api/v1/transcribe",
        files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
        data={"whisper_variant": "does_not_exist"},
    )
    assert res.status_code == 400


def test_benchmarks_missing_file_returns_empty_table(tmp_path: Path):
    client = _make_client(metrics_csv=str(tmp_path / "missing.csv"))
    res = client.get("/api/v1/benchmarks")
    assert res.status_code == 200
    data = res.json()
    assert data["rows"] == []
    assert "model_name" in data["columns"]

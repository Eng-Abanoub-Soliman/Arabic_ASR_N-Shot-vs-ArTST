"""Environment-driven configuration for the FastAPI Arabic ASR backend.

Centralizes all runtime knobs (Drive/HF checkpoint paths, device/dtype, CORS,
upload bounds, and mock mode) so neither transport routes nor domain services
read ``os.environ`` directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from app.gradio_demo import (
    DEFAULT_DRIVE_ROOT,
    DemoConfig,
    build_default_demo_config,
)


def _parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse common truthy/falsy env var strings safely."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_env(name: str, default: int) -> int:
    """Parse integer env vars with a strict fallback to avoid boot-time crashes."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class ApiSettings:
    """Immutable settings snapshot used to wire ``ASRService`` and FastAPI."""

    whisper_ckpt: str | None = None
    artst_ckpt: str | None = None
    drive_root: str = DEFAULT_DRIVE_ROOT
    device: str = "cuda"
    dtype: str = "bf16"
    cache_dir: str | None = None
    metrics_csv: str = "results/comparison/all_metrics.csv"
    repetition_guard: bool = True
    mock_mode: bool = False
    max_upload_mb: int = 25
    cors_origins: str = "*"

    @classmethod
    def from_env(cls) -> "ApiSettings":
        """Build settings from process environment variables with safe defaults."""
        return cls(
            whisper_ckpt=os.getenv("WHISPER_CKPT") or None,
            artst_ckpt=os.getenv("ARTST_CKPT") or None,
            drive_root=os.getenv("DRIVE_ROOT", DEFAULT_DRIVE_ROOT),
            device=os.getenv("DEVICE", "cuda"),
            dtype=os.getenv("DTYPE", "bf16"),
            cache_dir=os.getenv("CACHE_DIR") or None,
            metrics_csv=os.getenv("METRICS_CSV", "results/comparison/all_metrics.csv"),
            repetition_guard=_parse_bool_env("REPETITION_GUARD", default=True),
            mock_mode=_parse_bool_env("MOCK_MODE", default=False),
            max_upload_mb=max(1, _parse_int_env("MAX_UPLOAD_MB", default=25)),
            cors_origins=os.getenv("CORS_ORIGINS", "*"),
        )


def build_api_demo_config(settings: ApiSettings) -> DemoConfig:
    """Delegate checkpoint discovery and fallback logic to ``app.gradio_demo``.

    Reusing ``build_default_demo_config`` guarantees the REST API discovers the
    exact same Drive checkpoints (`whisper_1h..full`, `artst_full`) and base
    Hugging Face fallback IDs as the Gradio demo.
    """
    return build_default_demo_config(
        whisper_ckpt=settings.whisper_ckpt,
        artst_ckpt=settings.artst_ckpt,
        drive_root=settings.drive_root,
        device=settings.device,
        dtype=settings.dtype,
        repetition_guard=settings.repetition_guard,
        metrics_csv=settings.metrics_csv,
        cache_dir=settings.cache_dir,
    )

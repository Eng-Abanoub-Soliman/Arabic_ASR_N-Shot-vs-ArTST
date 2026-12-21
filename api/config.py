from __future__ import annotations

import os
from dataclasses import dataclass

from app.gradio_demo import (
    DEFAULT_DRIVE_ROOT,
    DemoConfig,
    build_default_demo_config,
)


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class ApiSettings:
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

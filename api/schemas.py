"""Pydantic v2 DTOs defining the HTTP contract between FastAPI and Next.js.

Explicit response models prevent accidental serialization of internal paths,
Python objects, or raw tracebacks while mirroring ``web/src/types/asr.ts``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Lightweight readiness payload polled by the Vercel UI on mount."""

    status: str
    mock: bool
    device: str
    whisper_variants: list[str]
    artst_variants: list[str]


class ConfigResponse(BaseModel):
    """UI initialization metadata synced with the backend's discovered checkpoints."""

    whisper_variants: list[str]
    artst_variants: list[str]
    default_whisper: str
    default_artst: str
    default_repetition_guard: bool
    max_audio_sec: float
    max_upload_mb: int


class ModelOutputDTO(BaseModel):
    """Side-by-side output payload for a single ASR model family."""

    raw: str
    normalized: str
    alternatives: list[str] = Field(default_factory=list)
    latency_sec: float | None = None
    rtf: float | None = None


class LatencyRowDTO(BaseModel):
    """One row of the live per-clip latency & RTF table."""

    model: str
    variant: str
    decoding: str
    latency_sec: float | None = None
    rtf: float | None = None


class TranscribeResponse(BaseModel):
    """Full response returned by ``POST /api/v1/transcribe``."""

    whisper: ModelOutputDTO
    artst: ModelOutputDTO
    status_msg: str
    latency_rows: list[LatencyRowDTO]


class BenchmarksResponse(BaseModel):
    """Aggregated Phase 2 benchmark summary table backed by ``all_metrics.csv``."""

    columns: list[str]
    rows: list[dict[str, Any]]

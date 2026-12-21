from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    mock: bool
    device: str
    whisper_variants: list[str]
    artst_variants: list[str]


class ConfigResponse(BaseModel):
    whisper_variants: list[str]
    artst_variants: list[str]
    default_whisper: str
    default_artst: str
    default_repetition_guard: bool
    max_audio_sec: float
    max_upload_mb: int


class ModelOutputDTO(BaseModel):
    raw: str
    normalized: str
    alternatives: list[str] = Field(default_factory=list)
    latency_sec: float | None = None
    rtf: float | None = None


class LatencyRowDTO(BaseModel):
    model: str
    variant: str
    decoding: str
    latency_sec: float | None = None
    rtf: float | None = None


class TranscribeResponse(BaseModel):
    whisper: ModelOutputDTO
    artst: ModelOutputDTO
    status_msg: str
    latency_rows: list[LatencyRowDTO]


class BenchmarksResponse(BaseModel):
    columns: list[str]
    rows: list[dict[str, Any]]

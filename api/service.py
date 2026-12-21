"""Domain service orchestrating side-by-side Arabic ASR inference over HTTP.

Isolates concurrency control, threadpool offloading, and NaN-safe JSON mapping
from FastAPI transport code while delegating all ML/audio work to the existing
``app.gradio_demo`` and ``src/`` modules.
"""

from __future__ import annotations

import asyncio
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from api.config import ApiSettings, build_api_demo_config
from api.schemas import (
    BenchmarksResponse,
    ConfigResponse,
    HealthResponse,
    LatencyRowDTO,
    ModelOutputDTO,
    TranscribeResponse,
)
from app.gradio_demo import (
    ModelCache,
    load_benchmark_summary_table,
    run_both_detailed,
)
from src.common.inference_utils import parse_decoding_mode

_ALT_PREFIX_RE = re.compile(r"^\d+\.\s*")


def _clean_float(value: Any) -> float | None:
    """Convert numeric values to finite floats, mapping NaN/Inf/NA to ``None``.

    ``run_both_detailed`` writes ``np.nan`` into ``latency_df`` when a single
    model throws an exception; Python's strict JSON encoder rejects ``NaN``.
    """
    if value is None or pd.isna(value):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _clean_scalar(value: Any) -> Any:
    """Sanitize pandas cell values (NaN/Inf/numpy scalars) for JSON responses."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    # Convert numpy scalar types (int64, float64, bool_) to native Python values.
    if hasattr(value, "item"):
        try:
            item = value.item()
            if isinstance(item, float) and not math.isfinite(item):
                return None
            return item
        except (TypeError, ValueError):
            return str(value)
    return value


def _parse_alternatives(formatted: str) -> list[str]:
    """Parse numbered alternatives returned by ``run_both_detailed`` back into a list."""
    if not formatted or not formatted.strip():
        return []
    lines = [line.strip() for line in formatted.splitlines() if line.strip()]
    return [_ALT_PREFIX_RE.sub("", line) for line in lines]


class ASRService:
    """Concurrency-safe adapter over ``ModelCache`` and ``run_both_detailed``."""

    def __init__(self, settings: ApiSettings) -> None:
        self.settings = settings
        self.cfg = build_api_demo_config(settings)
        self.cache = ModelCache(self.cfg, mock=settings.mock_mode)
        # Serialize GPU inference requests so concurrent callers queue cleanly
        # instead of racing VRAM/CUDA kernels, while keeping FastAPI's event
        # loop free to answer GET /health checks during generation.
        self._infer_semaphore = asyncio.Semaphore(1)

    def get_health(self) -> HealthResponse:
        """Return readiness status without acquiring the inference lock."""
        return HealthResponse(
            status="ok",
            mock=self.settings.mock_mode,
            device=self.cfg.device,
            whisper_variants=list(self.cfg.whisper_variants.keys()),
            artst_variants=list(self.cfg.artst_variants.keys()),
        )

    def get_config(self) -> ConfigResponse:
        """Expose available model variants and UI defaults discovered at startup."""
        return ConfigResponse(
            whisper_variants=list(self.cfg.whisper_variants.keys()),
            artst_variants=list(self.cfg.artst_variants.keys()),
            default_whisper=self.cfg.default_whisper,
            default_artst=self.cfg.default_artst,
            default_repetition_guard=self.cfg.repetition_guard,
            max_audio_sec=self.cfg.max_audio_sec,
            max_upload_mb=self.settings.max_upload_mb,
        )

    def get_benchmarks(self) -> BenchmarksResponse:
        """Load the aggregated Phase 2 benchmark summary table with JSON-safe values."""
        df = load_benchmark_summary_table(self.cfg.metrics_csv)
        columns = [str(col) for col in df.columns]
        rows: list[dict[str, Any]] = []
        for record in df.to_dict(orient="records"):
            rows.append({str(k): _clean_scalar(v) for k, v in record.items()})
        return BenchmarksResponse(columns=columns, rows=rows)

    async def transcribe_file(
        self,
        audio_path: Path,
        *,
        decoding_mode: str = "greedy",
        num_beams: int = 5,
        whisper_variant: str | None = None,
        artst_variant: str | None = None,
        repetition_guard: bool = True,
    ) -> TranscribeResponse:
        """Validate decoding parameters and execute side-by-side ASR in a worker thread."""
        # Fail fast on invalid decoding mode/beam combinations before touching GPU/semaphore.
        spec = parse_decoding_mode(decoding_mode, num_beams=num_beams)

        chosen_whisper = (
            whisper_variant
            if whisper_variant and whisper_variant in self.cfg.whisper_variants
            else self.cfg.default_whisper
        )
        chosen_artst = (
            artst_variant
            if artst_variant and artst_variant in self.cfg.artst_variants
            else self.cfg.default_artst
        )

        # Reject explicitly provided unknown variant names instead of silently swapping models.
        if whisper_variant and whisper_variant not in self.cfg.whisper_variants:
            raise ValueError(
                f"Unknown whisper_variant {whisper_variant!r}. "
                f"Available: {list(self.cfg.whisper_variants.keys())}"
            )
        if artst_variant and artst_variant not in self.cfg.artst_variants:
            raise ValueError(
                f"Unknown artst_variant {artst_variant!r}. "
                f"Available: {list(self.cfg.artst_variants.keys())}"
            )

        async with self._infer_semaphore:
            raw_res = await asyncio.to_thread(
                run_both_detailed,
                str(audio_path),
                spec.name,
                spec.num_beams,
                chosen_whisper,
                chosen_artst,
                cache=self.cache,
                repetition_guard=repetition_guard,
            )

        latency_df = raw_res.get("latency_df")
        latency_rows: list[LatencyRowDTO] = []
        per_model_timing: dict[str, tuple[float | None, float | None]] = {}

        if isinstance(latency_df, pd.DataFrame) and not latency_df.empty:
            for row in latency_df.to_dict(orient="records"):
                model_label = str(row.get("Model", ""))
                lat = _clean_float(row.get("Latency (s)"))
                rtf = _clean_float(row.get("RTF"))
                latency_rows.append(
                    LatencyRowDTO(
                        model=model_label,
                        variant=str(row.get("Variant", "")),
                        decoding=str(row.get("Decoding", "")),
                        latency_sec=lat,
                        rtf=rtf,
                    )
                )
                key = model_label.lower()
                if "whisper" in key:
                    per_model_timing["whisper"] = (lat, rtf)
                elif "artst" in key:
                    per_model_timing["artst"] = (lat, rtf)

        w_lat, w_rtf = per_model_timing.get("whisper", (None, None))
        a_lat, a_rtf = per_model_timing.get("artst", (None, None))

        return TranscribeResponse(
            whisper=ModelOutputDTO(
                raw=str(raw_res.get("whisper_raw", "")),
                normalized=str(raw_res.get("whisper_norm", "")),
                alternatives=_parse_alternatives(str(raw_res.get("whisper_alts", ""))),
                latency_sec=w_lat,
                rtf=w_rtf,
            ),
            artst=ModelOutputDTO(
                raw=str(raw_res.get("artst_raw", "")),
                normalized=str(raw_res.get("artst_norm", "")),
                alternatives=_parse_alternatives(str(raw_res.get("artst_alts", ""))),
                latency_sec=a_lat,
                rtf=a_rtf,
            ),
            status_msg=str(raw_res.get("status_msg", "")),
            latency_rows=latency_rows,
        )

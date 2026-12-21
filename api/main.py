"""FastAPI HTTP transport layer and CLI entrypoint for Arabic ASR inference.

Handles multipart streaming bounds, audio magic-byte validation, temp-file
cleanup, CORS headers, and strict DTO error translation. All ML execution is
delegated to ``api.service.ASRService``.
"""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.config import ApiSettings
from api.schemas import (
    BenchmarksResponse,
    ConfigResponse,
    HealthResponse,
    TranscribeResponse,
)
from api.service import ASRService
from app.gradio_demo import DEFAULT_DRIVE_ROOT

logger = logging.getLogger(__name__)

_STREAM_CHUNK_BYTES = 64 * 1024
_ALLOWED_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mp4", ".webm", ".aiff", ".aif"}


def _detect_audio_container(header: bytes) -> str | None:
    """Inspect magic bytes of the first chunk instead of trusting client extensions/MIME.

    Returns a canonical safe extension when a known audio container signature is
    matched, or ``None`` if the payload looks like non-audio data (e.g., PNG/HTML/PDF).
    """
    if len(header) < 4:
        return None
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return ".wav"
    if header[:4] == b"fLaC":
        return ".flac"
    if header[:4] == b"OggS":
        return ".ogg"
    if header[:3] == b"ID3":
        return ".mp3"
    # Raw MPEG ADTS/MP3 frame sync: 11 leading 1-bits (0xFF followed by 0xE0 mask).
    if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return ".mp3"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return ".m4a"
    if header[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    if header[:4] == b"FORM":
        return ".aiff"
    return None


async def validate_and_save_upload(upload: UploadFile, max_bytes: int) -> Path:
    """Stream an uploaded audio file to temp disk with strict size and header guards.

    Prevents memory exhaustion (bounded 64 KB chunks), rejects empty or oversized
    payloads early, and cleans up partially written temp files on any error path.
    """
    first_chunk = await upload.read(_STREAM_CHUNK_BYTES)
    if not first_chunk:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    detected_ext = _detect_audio_container(first_chunk[:16])
    if detected_ext is None:
        raise HTTPException(
            status_code=415,
            detail="Unsupported or invalid audio format. Upload WAV, MP3, FLAC, OGG, M4A, or WebM.",
        )

    orig_ext = Path(upload.filename or "").suffix.lower()
    safe_ext = orig_ext if orig_ext in _ALLOWED_EXTS else detected_ext

    total_bytes = len(first_chunk)
    if total_bytes > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file exceeds maximum allowed size ({max_bytes // (1024 * 1024) or 1} MB).",
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=safe_ext) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(first_chunk)
            while True:
                chunk = await upload.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Audio file exceeds maximum allowed size "
                            f"({max_bytes // (1024 * 1024) or 1} MB)."
                        ),
                    )
                tmp.write(chunk)
        return tmp_path
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Factory creating a configured FastAPI app (used by both Uvicorn and tests)."""
    resolved = settings if settings is not None else ApiSettings.from_env()
    service = ASRService(resolved)
    max_bytes = max(1, resolved.max_upload_mb) * 1024 * 1024

    app = FastAPI(
        title="Arabic ASR Phase 2 API — Whisper vs. ArTST",
        version="1.0.0",
        description="REST inference backend serving Track A (Whisper-small) vs Track B (ArTST).",
    )
    app.state.asr_service = service
    app.state.max_upload_bytes = max_bytes

    raw_origins = resolved.cors_origins.strip()
    allow_origins = (
        ["*"]
        if raw_origins == "*"
        else [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    )
    # Wildcard CORS must keep allow_credentials=False per the Fetch/CORS spec.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return service.get_health()

    @app.get("/api/v1/config", response_model=ConfigResponse)
    async def get_config() -> ConfigResponse:
        return service.get_config()

    @app.get("/api/v1/benchmarks", response_model=BenchmarksResponse)
    async def get_benchmarks() -> BenchmarksResponse:
        return service.get_benchmarks()

    @app.post("/api/v1/transcribe", response_model=TranscribeResponse)
    async def transcribe(
        audio: UploadFile = File(...),
        decoding_mode: str = Form("greedy"),
        num_beams: int = Form(5),
        whisper_variant: str | None = Form(None),
        artst_variant: str | None = Form(None),
        repetition_guard: bool = Form(True),
    ) -> TranscribeResponse:
        tmp_path: Path | None = None
        try:
            tmp_path = await validate_and_save_upload(audio, max_bytes=app.state.max_upload_bytes)
            return await service.transcribe_file(
                tmp_path,
                decoding_mode=decoding_mode,
                num_beams=num_beams,
                whisper_variant=whisper_variant or None,
                artst_variant=artst_variant or None,
                repetition_guard=repetition_guard,
            )
        except HTTPException:
            raise
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unhandled transcription error")
            raise HTTPException(
                status_code=500,
                detail="Internal transcription error. Check server logs for details.",
            ) from exc
        finally:
            await audio.close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    return app


# Module-level ASGI app for `uvicorn api.main:app` or container runners.
app = create_app()


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint mirroring ``app/gradio_demo.py`` flags for Colab launching."""
    parser = argparse.ArgumentParser(description="Launch Arabic ASR Phase 2 FastAPI backend.")
    parser.add_argument("--whisper-ckpt", type=str, default=None)
    parser.add_argument("--artst-ckpt", type=str, default=None)
    parser.add_argument("--drive-root", type=str, default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--metrics-csv", type=str, default="results/comparison/all_metrics.csv")
    parser.add_argument("--no-repetition-guard", action="store_true")
    parser.add_argument("--max-upload-mb", type=int, default=25)
    parser.add_argument("--cors-origins", type=str, default="*")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)

    os.environ["CORS_ORIGINS"] = args.cors_origins
    settings = ApiSettings(
        whisper_ckpt=args.whisper_ckpt,
        artst_ckpt=args.artst_ckpt,
        drive_root=args.drive_root,
        device=args.device,
        dtype=args.dtype,
        cache_dir=args.cache_dir,
        metrics_csv=args.metrics_csv,
        repetition_guard=not args.no_repetition_guard,
        mock_mode=args.mock,
        max_upload_mb=max(1, args.max_upload_mb),
        cors_origins=args.cors_origins,
    )

    import uvicorn

    configured_app = create_app(settings)
    uvicorn.run(configured_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

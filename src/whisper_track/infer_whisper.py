"""Track A (Paper 1: N-Shot Whisper) uniform inference wrapper.

Implements docs/PHASE2_PLAN.md (§2.2 & §4.3) and docs/REPO_STRUCTURE.md (§4):
- WhisperTranscriber implementing the shared Transcriber protocol
- Decoding modes resolved strictly via src.common.inference_utils.parse_decoding_mode
- Inputs cast via cast_model_inputs; normalized_text via get_normalizer
- Zero-shot whisper_small_0h preserves stock suppress_tokens; fine-tuned clears suppress_tokens;
  begin_suppress_tokens is NEVER cleared
- Post-generation repetition_guard (default OFF for benchmarks, ON for Gradio demo)
- Thread-safe 4-arg transcribe_audio() matching REPO_STRUCTURE §4 exactly
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.common.audio_utils import load_and_resample
from src.common.inference_utils import (
    Transcriber,
    cast_model_inputs,
    get_normalizer,
    parse_decoding_mode,
)
from src.common.io_utils import load_yaml_config
from src.whisper_track.model_whisper import configure_generation, load_processor

PathLike = str | Path

TARGET_SR = 16000
MAX_AUDIO_SEC = 30.0
MAX_AUDIO_SAMPLES = int(TARGET_SR * MAX_AUDIO_SEC)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}

_DEFAULT_LOCK = threading.Lock()
_DEFAULT_TRANSCRIBER: Transcriber | None = None


def truncate_repetition_loop(
    text: str,
    *,
    max_ngram: int = 8,
    min_repeats: int = 3,
) -> tuple[str, bool]:
    """Truncate text at the first n-gram repeating consecutively >= ``min_repeats`` times.

    Returns ``(processed_text, guard_triggered)``.
    """
    tokens = text.split()
    n_tok = len(tokens)
    if n_tok < min_repeats:
        return text, False

    for i in range(n_tok):
        max_n = min(max_ngram, (n_tok - i) // min_repeats)
        for n in range(1, max_n + 1):
            unit = tokens[i : i + n]
            if all(
                tokens[i + r * n : i + (r + 1) * n] == unit for r in range(1, min_repeats)
            ):
                truncated = " ".join(tokens[: i + n])
                return truncated, True

    return text, False


def _resolve_device_and_dtype(device: str, dtype: str | torch.dtype) -> tuple[torch.device, torch.dtype]:
    if device.startswith("cuda") and not torch.cuda.is_available():
        resolved_device = torch.device("cpu")
    else:
        resolved_device = torch.device(device)

    if isinstance(dtype, torch.dtype):
        resolved_dtype = dtype
    else:
        key = str(dtype).strip().lower()
        if key not in _DTYPE_MAP:
            raise ValueError(f"Unsupported dtype {dtype!r}. Expected one of {sorted(_DTYPE_MAP)}.")
        resolved_dtype = _DTYPE_MAP[key]

    if resolved_device.type == "cpu" and resolved_dtype == torch.float16:
        resolved_dtype = torch.float32
    elif (
        resolved_device.type == "cuda"
        and resolved_dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        resolved_dtype = torch.float16

    return resolved_device, resolved_dtype


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


class WhisperTranscriber:
    """Batch & single-clip Whisper transcriber conforming to the shared Transcriber protocol."""

    def __init__(
        self,
        model: WhisperForConditionalGeneration,
        processor: WhisperProcessor,
        *,
        model_name: str,
        device: torch.device,
        finetuned: bool = True,
        repetition_guard: bool = False,
        max_new_tokens_greedy: int = 440,
        max_new_tokens_beam: int = 440,
        normalizer: Callable[[str], str] | None = None,
        data_config_path: PathLike = "configs/data_config.yaml",
    ) -> None:
        self.model = model
        self.processor = processor
        self.model_name = model_name
        self.device = device
        self.finetuned = finetuned
        self.repetition_guard = bool(repetition_guard)
        self.max_new_tokens_greedy = int(max_new_tokens_greedy)
        self.max_new_tokens_beam = int(max_new_tokens_beam)
        self.normalizer = normalizer if normalizer is not None else get_normalizer(data_config_path)
        self._lock = threading.Lock()

    def _clip_and_resample(self, arrays: Sequence[np.ndarray], sampling_rate: int) -> list[np.ndarray]:
        prepared: list[np.ndarray] = []
        for arr in arrays:
            wav, _ = load_and_resample((np.asarray(arr, dtype=np.float32), sampling_rate), target_sr=TARGET_SR)
            if len(wav) > MAX_AUDIO_SAMPLES:
                wav = wav[:MAX_AUDIO_SAMPLES]
            prepared.append(wav)
        return prepared

    def transcribe_batch(
        self,
        arrays: Sequence[np.ndarray],
        sampling_rate: int = TARGET_SR,
        decoding_mode: str = "greedy",
        num_beams: int = 5,
        num_return_sequences: int = 1,
        return_confidence: bool = False,
        repetition_guard: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Transcribe a batch of 1D waveforms using greedy or beam search."""
        if not arrays:
            return []

        spec = parse_decoding_mode(decoding_mode, num_beams=num_beams)
        use_guard = self.repetition_guard if repetition_guard is None else bool(repetition_guard)
        max_new_tokens = (
            self.max_new_tokens_greedy if spec.num_beams == 1 else self.max_new_tokens_beam
        )
        n_ret = max(min(int(num_return_sequences), spec.num_beams), 1)

        prepared = self._clip_and_resample(arrays, sampling_rate)
        batch_size = len(prepared)

        with self._lock:
            configure_generation(
                self.model,
                decoding_mode=spec.name,
                num_beams=spec.num_beams,
                max_new_tokens=max_new_tokens,
                finetuned=self.finetuned,
            )

            _sync_cuda(self.device)
            t0 = time.perf_counter()

            feats = self.processor.feature_extractor(
                prepared,
                sampling_rate=TARGET_SR,
                return_tensors="pt",
            )
            model_inputs = cast_model_inputs(
                {"input_features": feats["input_features"]},
                device=self.device,
                dtype=self.model.dtype,
            )

            gen_kwargs: dict[str, Any] = {
                "num_beams": spec.num_beams,
                "num_return_sequences": n_ret,
                "max_new_tokens": max_new_tokens,
                "no_repeat_ngram_size": 0,
                "do_sample": False,
                "language": "arabic",
                "task": "transcribe",
                "use_cache": True,
            }
            if return_confidence:
                gen_kwargs["return_dict_in_generate"] = True
                gen_kwargs["output_scores"] = True

            with torch.inference_mode():
                gen_out = self.model.generate(**model_inputs, **gen_kwargs)

            sequences = gen_out.sequences if return_confidence else gen_out
            decoded = self.processor.batch_decode(sequences, skip_special_tokens=True)

            _sync_cuda(self.device)
            elapsed = time.perf_counter() - t0

        amortized_latency = elapsed / float(batch_size)

        confidences: list[float] | None = None
        if return_confidence and getattr(gen_out, "scores", None):
            try:
                beam_indices = getattr(gen_out, "beam_indices", None)
                t_scores = self.model.compute_transition_scores(
                    sequences,
                    gen_out.scores,
                    beam_indices=beam_indices,
                    normalize_logits=True,
                )
                confidences = []
                for i in range(batch_size):
                    row_scores = t_scores[i * n_ret].detach().float().cpu().numpy()
                    finite = row_scores[np.isfinite(row_scores)]
                    confidences.append(float(np.exp(finite).mean()) if finite.size else 0.0)
            except (RuntimeError, ValueError, AttributeError):
                confidences = [0.0] * batch_size

        results: list[dict[str, Any]] = []
        for i in range(batch_size):
            group = [s.strip() for s in decoded[i * n_ret : (i + 1) * n_ret]]
            top_text = group[0] if group else ""
            alts = group[:3] if n_ret > 1 else []

            guard_triggered = False
            if use_guard:
                top_text, guard_triggered = truncate_repetition_loop(top_text)

            rec: dict[str, Any] = {
                "text": top_text,
                "normalized_text": self.normalizer(top_text),
                "latency_sec": amortized_latency,
                "model": self.model_name,
                "alternatives": alts,
            }
            if use_guard:
                rec["guard_triggered"] = guard_triggered
            if confidences is not None:
                rec["confidence"] = confidences[i]
            results.append(rec)

        return results


def load_transcriber(
    checkpoint: PathLike,
    model_name: str,
    device: str = "cuda",
    dtype: str = "bf16",
    cache_dir: str | None = None,
    repetition_guard: bool = False,
    *,
    config_path: PathLike = "configs/whisper_config.yaml",
    data_config_path: PathLike = "configs/data_config.yaml",
) -> WhisperTranscriber:
    """Load a Whisper checkpoint (zero-shot or fine-tuned) as a ``WhisperTranscriber``."""
    cfg = load_yaml_config(config_path)
    dec_cfg = cfg.get("decoding", {})
    max_new_greedy = int(dec_cfg.get("greedy", {}).get("max_new_tokens", 440))
    max_new_beam = int(dec_cfg.get("beam", {}).get("max_new_tokens", 440))

    resolved_device, resolved_dtype = _resolve_device_and_dtype(device, dtype)

    ckpt_str = str(checkpoint)
    is_zeroshot = (model_name == "whisper_small_0h") or (ckpt_str.strip() == "openai/whisper-small")
    finetuned = not is_zeroshot

    load_kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        load_kwargs["cache_dir"] = cache_dir

    processor = load_processor(ckpt_str, cache_dir=cache_dir)
    model = WhisperForConditionalGeneration.from_pretrained(ckpt_str, **load_kwargs)
    model.config.use_cache = True
    if hasattr(model.config, "forced_decoder_ids"):
        model.config.forced_decoder_ids = None
    configure_generation(
        model,
        decoding_mode="greedy",
        max_new_tokens=max_new_greedy,
        finetuned=finetuned,
    )
    model.to(device=resolved_device, dtype=resolved_dtype)
    model.eval()

    return WhisperTranscriber(
        model=model,
        processor=processor,
        model_name=model_name,
        device=resolved_device,
        finetuned=finetuned,
        repetition_guard=repetition_guard,
        max_new_tokens_greedy=max_new_greedy,
        max_new_tokens_beam=max_new_beam,
        data_config_path=data_config_path,
    )


def set_default_transcriber(transcriber: Transcriber) -> None:
    """Register the module-level default transcriber used by :func:`transcribe_audio`."""
    global _DEFAULT_TRANSCRIBER
    with _DEFAULT_LOCK:
        _DEFAULT_TRANSCRIBER = transcriber


def transcribe_audio(
    audio_path_or_array: Any,
    sampling_rate: int = 16000,
    decoding_mode: str = "greedy",
    num_beams: int = 5,
) -> dict[str, Any]:
    """Uniform 4-argument single-clip inference callable (docs/REPO_STRUCTURE.md §4)."""
    with _DEFAULT_LOCK:
        transcriber = _DEFAULT_TRANSCRIBER
    if transcriber is None:
        raise RuntimeError(
            "No default Whisper transcriber is set. "
            "Call set_default_transcriber(load_transcriber(...)) first."
        )

    if isinstance(audio_path_or_array, np.ndarray):
        wav, sr = load_and_resample((audio_path_or_array, sampling_rate), target_sr=TARGET_SR)
    else:
        wav, sr = load_and_resample(audio_path_or_array, target_sr=TARGET_SR)

    spec = parse_decoding_mode(decoding_mode, num_beams=num_beams)
    n_ret = min(3, spec.num_beams) if spec.num_beams > 1 else 1

    with _DEFAULT_LOCK:
        out = transcriber.transcribe_batch(
            [wav],
            sampling_rate=sr,
            decoding_mode=spec.name,
            num_beams=spec.num_beams,
            num_return_sequences=n_ret,
        )[0]
    if spec.num_beams == 1:
        out["alternatives"] = []
    return out

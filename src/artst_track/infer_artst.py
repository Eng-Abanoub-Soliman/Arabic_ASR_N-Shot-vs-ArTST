"""Track B (Paper 2: ArTST / SpeechT5ForSpeechToText) uniform inference wrapper.

Implements docs/PHASE2_PLAN.md (§2.2 & §5.3) and docs/REPO_STRUCTURE.md (§4):
- ArTSTTranscriber implementing the shared Transcriber protocol
- Decoding modes resolved strictly via src.common.inference_utils.parse_decoding_mode
- Mandatory processor(audio=..., sampling_rate=16000, padding=True, return_attention_mask=True)
- Inputs cast via cast_model_inputs (input_values -> model.dtype, attention_mask stays torch.long)
- Asserts max_length <= model.config.max_text_positions (450 for greedy / beam_5 / beam_10)
- Re-enables model.config.use_cache = True for inference
- repetition_guard accepted for interface symmetry (default False, no-op per §5.3)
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
from transformers import SpeechT5ForSpeechToText, SpeechT5Processor

from src.artst_track.model_artst import load_tokenizer_and_processor
from src.common.audio_utils import load_and_resample
from src.common.inference_utils import (
    Transcriber,
    cast_model_inputs,
    get_normalizer,
    parse_decoding_mode,
)
from src.common.io_utils import load_yaml_config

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


class ArTSTTranscriber:
    """Batch & single-clip ArTST transcriber conforming to the shared Transcriber protocol."""

    def __init__(
        self,
        model: SpeechT5ForSpeechToText,
        processor: SpeechT5Processor,
        *,
        model_name: str,
        device: torch.device,
        repetition_guard: bool = False,
        max_length_greedy: int = 450,
        max_length_beam: int = 450,
        max_length_beam_paper: int = 450,
        normalizer: Callable[[str], str] | None = None,
        data_config_path: PathLike = "configs/data_config.yaml",
    ) -> None:
        self.model = model
        self.processor = processor
        self.model_name = model_name
        self.device = device
        self.repetition_guard = bool(repetition_guard)
        self.max_length_greedy = int(max_length_greedy)
        self.max_length_beam = int(max_length_beam)
        self.max_length_beam_paper = int(max_length_beam_paper)
        self.normalizer = normalizer if normalizer is not None else get_normalizer(data_config_path)
        self._lock = threading.Lock()

        max_pos = int(getattr(self.model.config, "max_text_positions", 450))
        for label, val in (
            ("greedy", self.max_length_greedy),
            ("beam", self.max_length_beam),
            ("beam_paper", self.max_length_beam_paper),
        ):
            assert val <= max_pos, (
                f"ArTST decoding.{label}.max_length ({val}) exceeds "
                f"model.config.max_text_positions ({max_pos})"
            )

    def _clip_and_resample(self, arrays: Sequence[np.ndarray], sampling_rate: int) -> list[np.ndarray]:
        prepared: list[np.ndarray] = []
        for arr in arrays:
            wav, _ = load_and_resample((np.asarray(arr, dtype=np.float32), sampling_rate), target_sr=TARGET_SR)
            if len(wav) > MAX_AUDIO_SAMPLES:
                wav = wav[:MAX_AUDIO_SAMPLES]
            prepared.append(wav)
        return prepared

    def _max_length_for_beams(self, num_beams: int) -> int:
        if num_beams == 1:
            return self.max_length_greedy
        if num_beams >= 10:
            return self.max_length_beam_paper
        return self.max_length_beam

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

        # Accepted for interface symmetry with Track A (§5.3: no-op unless explicitly implemented)
        _ = self.repetition_guard if repetition_guard is None else bool(repetition_guard)

        spec = parse_decoding_mode(decoding_mode, num_beams=num_beams)
        max_length = self._max_length_for_beams(spec.num_beams)
        max_pos = int(getattr(self.model.config, "max_text_positions", 450))
        assert max_length <= max_pos, (
            f"Requested max_length ({max_length}) exceeds model.config.max_text_positions ({max_pos})"
        )

        n_ret = max(min(int(num_return_sequences), spec.num_beams), 1)
        prepared = self._clip_and_resample(arrays, sampling_rate)
        batch_size = len(prepared)

        with self._lock:
            _sync_cuda(self.device)
            t0 = time.perf_counter()

            # Mandatory padding=True and return_attention_mask=True (identical to SpeechT5ASRCollator)
            raw_inputs = self.processor(
                audio=prepared,
                sampling_rate=TARGET_SR,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            model_inputs = cast_model_inputs(
                {
                    "input_values": raw_inputs["input_values"],
                    "attention_mask": raw_inputs["attention_mask"],
                },
                device=self.device,
                dtype=self.model.dtype,
            )

            gen_kwargs: dict[str, Any] = {
                "max_length": max_length,
                "num_beams": spec.num_beams,
                "num_return_sequences": n_ret,
                "do_sample": False,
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

            rec: dict[str, Any] = {
                "text": top_text,
                "normalized_text": self.normalizer(top_text),
                "latency_sec": amortized_latency,
                "model": self.model_name,
                "alternatives": alts,
            }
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
    config_path: PathLike = "configs/artst_config.yaml",
    data_config_path: PathLike = "configs/data_config.yaml",
) -> ArTSTTranscriber:
    """Load an ArTST checkpoint (zero-shot or fine-tuned) as an ``ArTSTTranscriber``."""
    cfg = load_yaml_config(config_path)
    dec_cfg = cfg.get("decoding", {})
    max_len_greedy = int(dec_cfg.get("greedy", {}).get("max_length", 450))
    max_len_beam = int(dec_cfg.get("beam", {}).get("max_length", 450))
    max_len_beam_paper = int(dec_cfg.get("beam_paper", {}).get("max_length", 450))

    resolved_device, resolved_dtype = _resolve_device_and_dtype(device, dtype)

    load_kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        load_kwargs["cache_dir"] = cache_dir

    _, processor = load_tokenizer_and_processor(checkpoint, cache_dir=cache_dir)
    model = SpeechT5ForSpeechToText.from_pretrained(str(checkpoint), **load_kwargs)
    model.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.use_cache = True
    model.to(device=resolved_device, dtype=resolved_dtype)
    model.eval()

    return ArTSTTranscriber(
        model=model,
        processor=processor,
        model_name=model_name,
        device=resolved_device,
        repetition_guard=repetition_guard,
        max_length_greedy=max_len_greedy,
        max_length_beam=max_len_beam,
        max_length_beam_paper=max_len_beam_paper,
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
            "No default ArTST transcriber is set. "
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

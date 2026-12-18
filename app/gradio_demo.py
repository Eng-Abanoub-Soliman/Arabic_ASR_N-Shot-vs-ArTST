"""Side-by-side Gradio Live Demo UI comparing Track A (Whisper) vs Track B (ArTST).

Implements docs/PHASE2_PLAN.md (§6.2 & Gate G6) and docs/REPO_STRUCTURE.md:
- Microphone recording + file upload + optional sample audio clips
- Side-by-side Whisper vs. ArTST outputs (raw + normalized Arabic text + beam alternatives)
- Greedy / Beam toggle with num_beams slider (2-10) via parse_decoding_mode
- Whisper N-shot variant dropdown & ArTST variant dropdown (LRU ModelCache, VRAM-safe)
- Whisper repetition_guard=True by default in the UI (benchmarks keep it OFF)
- Per-model latency & RTF table + loaded benchmark summary table if results/comparison/all_metrics.csv exists
- Robust handling of None/empty/short/silent/>30s audio and per-model exceptions
- Clean fallback to pretrained base models when Drive checkpoints are omitted/missing
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.audio_utils import load_and_resample
from src.common.inference_utils import Transcriber, get_normalizer, parse_decoding_mode
from src.common.io_utils import load_json

PathLike = str | Path

TARGET_SR = 16000
MIN_AUDIO_SEC = 0.1
SILENCE_PEAK_THRESHOLD = 1e-4
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/Arabic_ASR_Phase2"

WHISPER_BASE_ID = "openai/whisper-small"
ARTST_BASE_ID = "MBZUAI/artst_asr"

LATENCY_COLUMNS: list[str] = ["Model", "Variant", "Decoding", "Latency (s)", "RTF"]


@dataclass
class DemoConfig:
    """Configuration for the side-by-side Arabic ASR Gradio demo."""

    whisper_variants: dict[str, str] = field(
        default_factory=lambda: {"0h (zero-shot)": WHISPER_BASE_ID}
    )
    artst_variants: dict[str, str] = field(
        default_factory=lambda: {"0-shot": ARTST_BASE_ID}
    )
    default_whisper: str = "0h (zero-shot)"
    default_artst: str = "0-shot"
    device: str = "cuda"
    dtype: str = "bf16"
    max_audio_sec: float = 30.0
    cache_size: int = 2
    repetition_guard: bool = True
    metrics_csv: str = "results/comparison/all_metrics.csv"
    sample_clips_dir: str | None = None
    cache_dir: str | None = None
    data_config_path: str = "configs/data_config.yaml"


def _resolve_artst_selected_checkpoint(
    selection_json: PathLike = "results/artst/selection.json",
    drive_root: PathLike = DEFAULT_DRIVE_ROOT,
) -> str | None:
    sel_path = Path(selection_json)
    if sel_path.exists():
        try:
            data = load_json(sel_path)
            ckpt = data.get("winner_checkpoint") or data.get("final_best_dir")
            if ckpt and Path(ckpt).exists():
                return str(ckpt)
        except (OSError, ValueError):
            pass
    default_full = Path(drive_root) / "checkpoints" / "artst_full" / "final_best"
    if default_full.exists():
        return str(default_full)
    return None


def build_default_demo_config(
    *,
    whisper_ckpt: str | None = None,
    artst_ckpt: str | None = None,
    drive_root: PathLike = DEFAULT_DRIVE_ROOT,
    device: str = "cuda",
    dtype: str = "bf16",
    repetition_guard: bool = True,
    metrics_csv: str = "results/comparison/all_metrics.csv",
    sample_clips_dir: str | None = None,
    cache_dir: str | None = None,
) -> DemoConfig:
    """Build a ``DemoConfig`` discovering available Drive checkpoints with base-model fallbacks."""
    ckpt_root = Path(drive_root) / "checkpoints"

    whisper_variants: dict[str, str] = {"0h (zero-shot)": WHISPER_BASE_ID}
    for label, run_dir in (
        ("1h", "whisper_1h"),
        ("2h", "whisper_2h"),
        ("4h", "whisper_4h"),
        ("8h", "whisper_8h"),
        ("16h", "whisper_16h"),
        ("Full", "whisper_full"),
    ):
        cand = ckpt_root / run_dir / "final_best"
        if cand.exists():
            whisper_variants[label] = str(cand)

    if whisper_ckpt:
        whisper_variants["Full"] = str(whisper_ckpt)

    default_whisper = "Full" if "Full" in whisper_variants else "0h (zero-shot)"

    artst_variants: dict[str, str] = {"0-shot": ARTST_BASE_ID}
    if artst_ckpt:
        artst_variants["Full"] = str(artst_ckpt)
    else:
        discovered = _resolve_artst_selected_checkpoint(drive_root=drive_root)
        if discovered:
            artst_variants["Full"] = discovered

    default_artst = "Full" if "Full" in artst_variants else "0-shot"

    return DemoConfig(
        whisper_variants=whisper_variants,
        artst_variants=artst_variants,
        default_whisper=default_whisper,
        default_artst=default_artst,
        device=device,
        dtype=dtype,
        repetition_guard=repetition_guard,
        metrics_csv=metrics_csv,
        sample_clips_dir=sample_clips_dir,
        cache_dir=cache_dir,
    )


class _MockTranscriber:
    """Fast CPU-only mock transcriber used with ``--mock`` and unit tests."""

    def __init__(self, model_name: str, family: str, data_config_path: str) -> None:
        self.model_name = model_name
        self.family = family
        self.normalizer = get_normalizer(data_config_path)

    def transcribe_batch(
        self,
        arrays,
        sampling_rate: int = TARGET_SR,
        decoding_mode: str = "greedy",
        num_beams: int = 5,
        num_return_sequences: int = 1,
        return_confidence: bool = False,
        repetition_guard: bool | None = None,
    ) -> list[dict[str, Any]]:
        spec = parse_decoding_mode(decoding_mode, num_beams=num_beams)
        base_text = (
            "الذكاء الاصطناعي يغير العالم."
            if self.family == "whisper"
            else "الذكاء الاصطناعي يغير العالم"
        )
        n_ret = max(min(int(num_return_sequences), spec.num_beams), 1)
        alts = (
            [f"{base_text} (beam {k + 1})" for k in range(min(3, n_ret))]
            if spec.num_beams > 1 and n_ret > 1
            else []
        )
        return [
            {
                "text": base_text,
                "normalized_text": self.normalizer(base_text),
                "latency_sec": 0.08 if self.family == "whisper" else 0.05,
                "model": self.model_name,
                "alternatives": alts,
            }
            for _ in arrays
        ]


class ModelCache:
    """Thread-safe LRU cache of loaded Whisper / ArTST transcribers (VRAM-safe on 8 GB GPUs)."""

    def __init__(
        self,
        cfg: DemoConfig,
        *,
        mock: bool = False,
        whisper_loader: Callable[..., Transcriber] | None = None,
        artst_loader: Callable[..., Transcriber] | None = None,
    ) -> None:
        self.cfg = cfg
        self.mock = mock
        self._whisper_loader = whisper_loader
        self._artst_loader = artst_loader
        self._cache: OrderedDict[tuple[str, str], Transcriber] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.gpu_lock = threading.Lock()

    def _resolve_checkpoint(self, family: str, variant: str) -> tuple[str, str]:
        if family == "whisper":
            variants = self.cfg.whisper_variants
            fallback_ckpt = WHISPER_BASE_ID
            ckpt = variants.get(variant, fallback_ckpt)
            model_name = (
                "whisper_small_0h"
                if ckpt == WHISPER_BASE_ID
                else f"whisper_small_{variant.lower().replace(' ', '_')}"
            )
            return ckpt, model_name
        if family == "artst":
            variants = self.cfg.artst_variants
            fallback_ckpt = ARTST_BASE_ID
            ckpt = variants.get(variant, fallback_ckpt)
            model_name = "artst_zeroshot" if ckpt == ARTST_BASE_ID else "artst_full"
            return ckpt, model_name
        raise ValueError(f"Unknown model family {family!r}. Expected 'whisper' or 'artst'.")

    def _load(self, family: str, variant: str) -> Transcriber:
        ckpt, model_name = self._resolve_checkpoint(family, variant)
        if self.mock:
            return _MockTranscriber(model_name, family, self.cfg.data_config_path)

        if family == "whisper":
            loader = self._whisper_loader
            if loader is None:
                mod = importlib.import_module("src.whisper_track.infer_whisper")
                loader = mod.load_transcriber
            return loader(
                checkpoint=ckpt,
                model_name=model_name,
                device=self.cfg.device,
                dtype=self.cfg.dtype,
                cache_dir=self.cfg.cache_dir,
                repetition_guard=self.cfg.repetition_guard,
            )

        loader = self._artst_loader
        if loader is None:
            mod = importlib.import_module("src.artst_track.infer_artst")
            loader = mod.load_transcriber
        return loader(
            checkpoint=ckpt,
            model_name=model_name,
            device=self.cfg.device,
            dtype=self.cfg.dtype,
            cache_dir=self.cfg.cache_dir,
            repetition_guard=False,
        )

    def get(self, family: str, variant: str) -> Transcriber:
        key = (family, variant)
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        transcriber = self._load(family, variant)

        with self._cache_lock:
            self._cache[key] = transcriber
            self._cache.move_to_end(key)
            while len(self._cache) > max(1, int(self.cfg.cache_size)):
                self._cache.popitem(last=False)
                self._release_gpu_memory()
            return transcriber

    @staticmethod
    def _release_gpu_memory() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def _empty_latency_df() -> pd.DataFrame:
    return pd.DataFrame(columns=LATENCY_COLUMNS)


def _format_alternatives(alts: list[str]) -> str:
    if not alts:
        return ""
    return "\n".join(f"{idx + 1}. {text}" for idx, text in enumerate(alts))


def _load_audio_input(
    audio_input: Any,
    max_audio_sec: float,
) -> tuple[np.ndarray | None, float, list[str]]:
    """Load, validate, resample (16 kHz mono), and truncate audio input."""
    warnings_list: list[str] = []
    if audio_input is None or (isinstance(audio_input, str) and not audio_input.strip()):
        return None, 0.0, ["No audio provided. Record via microphone or upload an audio file."]

    if isinstance(audio_input, (str, Path)) and not Path(audio_input).exists():
        return None, 0.0, [f"Audio file not found: {audio_input}"]

    try:
        # Gradio numpy tuples are (sr, array), whereas load_and_resample expects (array, sr)
        if isinstance(audio_input, tuple) and len(audio_input) == 2 and isinstance(audio_input[0], int):
            sr_in, arr_in = audio_input
            arr_np = np.asarray(arr_in)
            if np.issubdtype(arr_np.dtype, np.integer):
                info = np.iinfo(arr_np.dtype)
                scale = float(max(abs(info.min), info.max))
                arr_f32 = (arr_np.astype(np.float32) / scale).astype(np.float32)
            else:
                arr_f32 = arr_np.astype(np.float32)
            wav, sr = load_and_resample((arr_f32, sr_in), target_sr=TARGET_SR)
        else:
            wav, sr = load_and_resample(audio_input, target_sr=TARGET_SR, mono=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return None, 0.0, [f"Failed to read audio: {exc}"]

    if wav.size == 0:
        return None, 0.0, ["Audio clip is empty (0 samples)."]

    raw_dur = float(len(wav)) / float(sr)
    if raw_dur < MIN_AUDIO_SEC:
        return None, raw_dur, [
            f"Audio clip is too short ({raw_dur:.2f}s < {MIN_AUDIO_SEC:.1f}s minimum)."
        ]

    max_samples = round(max_audio_sec * sr)
    if len(wav) > max_samples:
        wav = wav[:max_samples]
        warnings_list.append(
            f"Clip exceeded {max_audio_sec:.0f}s ({raw_dur:.1f}s); truncated to {max_audio_sec:.0f}s."
        )

    peak = float(np.max(np.abs(wav)))
    if peak < SILENCE_PEAK_THRESHOLD:
        warnings_list.append("Audio appears near-silent (peak amplitude < 1e-4); output may be empty.")

    actual_dur = float(len(wav)) / float(sr)
    return wav, actual_dur, warnings_list


def run_both_detailed(
    audio_path: Any,
    decoding_mode: str,
    num_beams: int,
    whisper_variant: str,
    artst_variant: str,
    *,
    cache: ModelCache,
    repetition_guard: bool | None = None,
) -> dict[str, Any]:
    """Run Whisper and ArTST side-by-side with full raw/norm/alternatives/RTF diagnostics."""
    wav, audio_sec, notes = _load_audio_input(audio_path, max_audio_sec=cache.cfg.max_audio_sec)
    if wav is None:
        return {
            "whisper_raw": "",
            "whisper_norm": "",
            "whisper_alts": "",
            "artst_raw": "",
            "artst_norm": "",
            "artst_alts": "",
            "status_msg": " | ".join(notes),
            "latency_df": _empty_latency_df(),
        }

    try:
        spec = parse_decoding_mode(decoding_mode, num_beams=int(num_beams))
    except (TypeError, ValueError) as exc:
        return {
            "whisper_raw": "",
            "whisper_norm": "",
            "whisper_alts": "",
            "artst_raw": "",
            "artst_norm": "",
            "artst_alts": "",
            "status_msg": f"Invalid decoding settings: {exc}",
            "latency_df": _empty_latency_df(),
        }

    n_ret = min(3, spec.num_beams) if spec.num_beams > 1 else 1
    use_guard = cache.cfg.repetition_guard if repetition_guard is None else bool(repetition_guard)

    outputs: dict[str, dict[str, Any]] = {}
    latency_rows: list[dict[str, Any]] = []

    for family, variant, label in (
        ("whisper", whisper_variant, "Whisper-small"),
        ("artst", artst_variant, "ArTST"),
    ):
        try:
            transcriber = cache.get(family, variant)
            with cache.gpu_lock:
                t0 = time.perf_counter()
                res = transcriber.transcribe_batch(
                    [wav],
                    sampling_rate=TARGET_SR,
                    decoding_mode=spec.name,
                    num_beams=spec.num_beams,
                    num_return_sequences=n_ret,
                    repetition_guard=use_guard if family == "whisper" else False,
                )[0]
                wall = time.perf_counter() - t0
            lat = float(res.get("latency_sec", wall))
            rtf = lat / audio_sec if audio_sec > 0 else 0.0
            outputs[family] = res
            latency_rows.append(
                {
                    "Model": label,
                    "Variant": variant,
                    "Decoding": spec.name,
                    "Latency (s)": round(lat, 4),
                    "RTF": round(rtf, 4),
                }
            )
            if res.get("guard_triggered"):
                notes.append(f"{label}: repetition guard truncated a hallucination loop.")
        except Exception as exc:  # noqa: BLE001 - isolate model failures in UI per G6
            notes.append(f"{label} ({variant}) failed: {exc}")
            outputs[family] = {
                "text": f"[Error: {exc}]",
                "normalized_text": "",
                "alternatives": [],
            }
            latency_rows.append(
                {
                    "Model": label,
                    "Variant": variant,
                    "Decoding": spec.name,
                    "Latency (s)": np.nan,
                    "RTF": np.nan,
                }
            )

    w_out = outputs["whisper"]
    a_out = outputs["artst"]
    status_parts = [f"Audio: {audio_sec:.2f}s | Decoding: {spec.name}"]
    if notes:
        status_parts.extend(notes)

    return {
        "whisper_raw": str(w_out.get("text", "")),
        "whisper_norm": str(w_out.get("normalized_text", "")),
        "whisper_alts": _format_alternatives(list(w_out.get("alternatives") or [])),
        "artst_raw": str(a_out.get("text", "")),
        "artst_norm": str(a_out.get("normalized_text", "")),
        "artst_alts": _format_alternatives(list(a_out.get("alternatives") or [])),
        "status_msg": " | ".join(status_parts),
        "latency_df": pd.DataFrame(latency_rows, columns=LATENCY_COLUMNS),
    }


def run_both(
    audio_path: Any,
    decoding_mode: str,
    num_beams: int,
    whisper_variant: str,
    artst_variant: str,
    *,
    cache: ModelCache,
    repetition_guard: bool | None = None,
) -> tuple[str, str, str, pd.DataFrame]:
    """§6.2 contract wrapper returning ``(whisper_text, artst_text, status_msg, latency_table)``."""
    res = run_both_detailed(
        audio_path,
        decoding_mode,
        num_beams,
        whisper_variant,
        artst_variant,
        cache=cache,
        repetition_guard=repetition_guard,
    )
    return res["whisper_raw"], res["artst_raw"], res["status_msg"], res["latency_df"]


def load_benchmark_summary_table(metrics_csv: PathLike) -> pd.DataFrame:
    """Load aggregated Phase 2 benchmark summary table if present on disk."""
    path = Path(metrics_csv)
    if not path.exists():
        return pd.DataFrame(
            columns=["model_name", "family", "train_hours", "test_key", "decoding_mode", "wer", "cer"]
        )
    df = pd.read_csv(path)
    preferred = [
        c
        for c in (
            "model_name",
            "family",
            "train_hours",
            "test_key",
            "decoding_mode",
            "wer",
            "cer",
            "wer_ci_lo",
            "wer_ci_hi",
            "n_clips",
            "rtf",
        )
        if c in df.columns
    ]
    return df[preferred] if preferred else df


def _discover_sample_clips(sample_clips_dir: PathLike | None) -> list[list[str]]:
    if not sample_clips_dir:
        return []
    root = Path(sample_clips_dir)
    if not root.is_dir():
        return []
    exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts)
    return [[str(p)] for p in files[:5]]


def build_demo(
    cfg: DemoConfig,
    mock: bool = False,
    *,
    cache: ModelCache | None = None,
) -> Any:
    """Construct the Gradio Blocks application for side-by-side Whisper vs. ArTST Arabic ASR."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    active_cache = cache if cache is not None else ModelCache(cfg, mock=mock)
    textbox_params = set(inspect.signature(gr.Textbox.__init__).parameters)
    rtl_kwargs: dict[str, Any] = {"rtl": True} if "rtl" in textbox_params else {}
    blocks_params = set(inspect.signature(gr.Blocks.__init__).parameters)
    blocks_kwargs: dict[str, Any] = {"title": "Arabic ASR Phase 2 — Whisper vs. ArTST"}
    if "analytics_enabled" in blocks_params:
        blocks_kwargs["analytics_enabled"] = False

    whisper_choices = list(cfg.whisper_variants.keys())
    artst_choices = list(cfg.artst_variants.keys())
    whisper_default = (
        cfg.default_whisper if cfg.default_whisper in whisper_choices else whisper_choices[0]
    )
    artst_default = cfg.default_artst if cfg.default_artst in artst_choices else artst_choices[0]

    benchmark_df = load_benchmark_summary_table(cfg.metrics_csv)
    sample_examples = _discover_sample_clips(cfg.sample_clips_dir)

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# Arabic ASR Live Demo — N-Shot Whisper vs. ArTST\n"
            "Record Arabic speech or upload an audio clip to compare **Track A (`openai/whisper-small`)** "
            "and **Track B (`MBZUAI/artst_asr`)** side by side with shared normalization and latency metrics."
        )

        with gr.Row():
            with gr.Column(scale=2):
                audio_in = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="Arabic Speech Input (16 kHz auto-resampled, capped at 30 s)",
                )
            with gr.Column(scale=1):
                whisper_dd = gr.Dropdown(
                    choices=whisper_choices,
                    value=whisper_default,
                    label="Track A — Whisper Variant",
                )
                artst_dd = gr.Dropdown(
                    choices=artst_choices,
                    value=artst_default,
                    label="Track B — ArTST Variant",
                )
                decoding_radio = gr.Radio(
                    choices=["greedy", "beam"],
                    value="greedy",
                    label="Decoding Mode",
                )
                beam_slider = gr.Slider(
                    minimum=2,
                    maximum=10,
                    step=1,
                    value=5,
                    label="Beam Width (used when Decoding Mode = beam)",
                )
                rep_guard_chk = gr.Checkbox(
                    value=cfg.repetition_guard,
                    label="Whisper Repetition Guard (truncates 3x n-gram loops)",
                )
                run_btn = gr.Button("Transcribe Both Models", variant="primary")

        status_box = gr.Textbox(
            label="Status",
            value="Ready. Record or upload an Arabic audio clip.",
            interactive=False,
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Track A — Whisper-small")
                w_raw = gr.Textbox(label="Raw Transcription", lines=3, interactive=False, **rtl_kwargs)
                w_norm = gr.Textbox(
                    label="Normalized Transcription (Shared Protocol)",
                    lines=2,
                    interactive=False,
                    **rtl_kwargs,
                )
                w_alts = gr.Textbox(
                    label="Top Beam Alternatives",
                    lines=3,
                    interactive=False,
                    **rtl_kwargs,
                )
            with gr.Column():
                gr.Markdown("### Track B — ArTST (SpeechT5)")
                a_raw = gr.Textbox(label="Raw Transcription", lines=3, interactive=False, **rtl_kwargs)
                a_norm = gr.Textbox(
                    label="Normalized Transcription (Shared Protocol)",
                    lines=2,
                    interactive=False,
                    **rtl_kwargs,
                )
                a_alts = gr.Textbox(
                    label="Top Beam Alternatives",
                    lines=3,
                    interactive=False,
                    **rtl_kwargs,
                )

        latency_tbl = gr.Dataframe(
            value=_empty_latency_df(),
            headers=LATENCY_COLUMNS,
            interactive=False,
            label="Live Per-Clip Latency & RTF",
        )

        if sample_examples:
            gr.Examples(
                examples=sample_examples,
                inputs=[audio_in],
                label="Sample Arabic Clips",
            )

        with gr.Accordion("Phase 2 Benchmark Summary Table (all_metrics.csv)", open=False):
            if benchmark_df.empty:
                gr.Markdown(
                    f"_No benchmark summary found at `{cfg.metrics_csv}` yet. "
                    "Run `notebooks/03_evaluate_and_plot_all.ipynb` to populate it._"
                )
            else:
                gr.Dataframe(value=benchmark_df, interactive=False)

        def _on_transcribe(
            audio_fp: Any,
            dec_mode: str,
            n_beams: int,
            w_var: str,
            a_var: str,
            rep_guard: bool,
        ):
            res = run_both_detailed(
                audio_fp,
                dec_mode,
                int(n_beams),
                w_var,
                a_var,
                cache=active_cache,
                repetition_guard=rep_guard,
            )
            return (
                res["whisper_raw"],
                res["whisper_norm"],
                res["whisper_alts"],
                res["artst_raw"],
                res["artst_norm"],
                res["artst_alts"],
                res["status_msg"],
                res["latency_df"],
            )

        run_btn.click(
            fn=_on_transcribe,
            inputs=[audio_in, decoding_radio, beam_slider, whisper_dd, artst_dd, rep_guard_chk],
            outputs=[w_raw, w_norm, w_alts, a_raw, a_norm, a_alts, status_box, latency_tbl],
        )

    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Launch Arabic ASR Phase 2 Gradio Demo.")
    parser.add_argument("--whisper-ckpt", type=str, default=None)
    parser.add_argument("--artst-ckpt", type=str, default=None)
    parser.add_argument("--drive-root", type=str, default=DEFAULT_DRIVE_ROOT)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--no-repetition-guard", action="store_true")
    parser.add_argument("--metrics-csv", type=str, default="results/comparison/all_metrics.csv")
    parser.add_argument("--samples-dir", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)

    cfg = build_default_demo_config(
        whisper_ckpt=args.whisper_ckpt,
        artst_ckpt=args.artst_ckpt,
        drive_root=args.drive_root,
        device=args.device,
        dtype=args.dtype,
        repetition_guard=not args.no_repetition_guard,
        metrics_csv=args.metrics_csv,
        sample_clips_dir=args.samples_dir,
        cache_dir=args.cache_dir,
    )
    demo = build_demo(cfg, mock=args.mock)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

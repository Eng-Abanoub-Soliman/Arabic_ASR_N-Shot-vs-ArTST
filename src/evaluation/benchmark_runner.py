"""Unified benchmark runner, completeness matrix checker, and results aggregator.

Implements docs/PHASE2_PLAN.md (§2.1, §2.4, §3.2):
- Single MODEL_REGISTRY for all 9 Track A (Whisper) and Track B (ArTST) models
- Never statically imports whisper_track or artst_track internals (loads adapter lazily)
- Truncates all eval clips to max_eval_sec (30 s) identically for both families (D8)
- Produces standardized prediction JSONLs and summary JSONs (§2.4)
- Batch-size-1 GPU-synchronized latency benchmark (run_latency_benchmark)
- Tier-1/2/3 completeness check (check_matrix) and long-format CSV aggregation (aggregate_results)
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.common.audio_utils import load_and_resample
from src.common.dataset_builder import load_test_dataset
from src.common.inference_utils import Transcriber, get_normalizer, parse_decoding_mode
from src.common.io_utils import (
    ensure_dir,
    load_json,
    load_yaml_config,
    make_prediction_record,
    save_json,
    save_jsonl,
)
from src.evaluation.metrics import bootstrap_ci, score_records, utterance_stats

PathLike = str | Path

DEFAULT_CHECKPOINT_ROOT = "/content/drive/MyDrive/Arabic_ASR_Phase2/checkpoints"

ALL_TEST_KEYS: tuple[str, ...] = (
    "test_1_cv18",
    "test_2_fleurs",
    "test_3_mgb3",
    "test_4_casablanca",
)


@dataclass(frozen=True)
class ModelSpec:
    """Registry entry for a Phase 2 model checkpoint."""

    model_name: str
    family: Literal["whisper", "artst"]
    checkpoint: str
    train_hours: float
    label: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "whisper_small_0h": ModelSpec(
        model_name="whisper_small_0h",
        family="whisper",
        checkpoint="openai/whisper-small",
        train_hours=0.0,
        label="Whisper-small (0h)",
    ),
    "whisper_small_1h": ModelSpec(
        model_name="whisper_small_1h",
        family="whisper",
        checkpoint=f"{DEFAULT_CHECKPOINT_ROOT}/whisper_1h/final_best",
        train_hours=1.0,
        label="Whisper-small (1h)",
    ),
    "whisper_small_2h": ModelSpec(
        model_name="whisper_small_2h",
        family="whisper",
        checkpoint=f"{DEFAULT_CHECKPOINT_ROOT}/whisper_2h/final_best",
        train_hours=2.0,
        label="Whisper-small (2h)",
    ),
    "whisper_small_4h": ModelSpec(
        model_name="whisper_small_4h",
        family="whisper",
        checkpoint=f"{DEFAULT_CHECKPOINT_ROOT}/whisper_4h/final_best",
        train_hours=4.0,
        label="Whisper-small (4h)",
    ),
    "whisper_small_8h": ModelSpec(
        model_name="whisper_small_8h",
        family="whisper",
        checkpoint=f"{DEFAULT_CHECKPOINT_ROOT}/whisper_8h/final_best",
        train_hours=8.0,
        label="Whisper-small (8h)",
    ),
    "whisper_small_16h": ModelSpec(
        model_name="whisper_small_16h",
        family="whisper",
        checkpoint=f"{DEFAULT_CHECKPOINT_ROOT}/whisper_16h/final_best",
        train_hours=16.0,
        label="Whisper-small (16h)",
    ),
    "whisper_small_full": ModelSpec(
        model_name="whisper_small_full",
        family="whisper",
        checkpoint=f"{DEFAULT_CHECKPOINT_ROOT}/whisper_full/final_best",
        train_hours=32.396,
        label="Whisper-small (Full)",
    ),
    "artst_zeroshot": ModelSpec(
        model_name="artst_zeroshot",
        family="artst",
        checkpoint="MBZUAI/artst_asr",
        train_hours=0.0,
        label="ArTST (0-shot)",
    ),
    "artst_full": ModelSpec(
        model_name="artst_full",
        family="artst",
        checkpoint=f"{DEFAULT_CHECKPOINT_ROOT}/artst_full/final_best",
        train_hours=32.396,
        label="ArTST (Full)",
    ),
}


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _get_gpu_name(device: str) -> str:
    try:
        import torch

        if device.startswith("cuda") and torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
        return "cpu"
    except (ImportError, RuntimeError):
        return "unknown"


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except (ImportError, RuntimeError):
        return "cpu"


def _resolve_predictions_root(
    predictions_root: PathLike | None,
    data_config_path: PathLike,
) -> Path:
    if predictions_root is not None:
        return Path(predictions_root)
    cfg = load_yaml_config(data_config_path)
    drive_pred = cfg.get("paths", {}).get("drive_predictions")
    if drive_pred and Path("/content/drive").exists():
        return Path(drive_pred)
    return Path("predictions")


def _load_model_transcriber(
    spec: ModelSpec,
    *,
    checkpoint: str,
    device: str,
    dtype: str,
    cache_dir: str | None,
) -> Transcriber:
    """Lazily load the track inference adapter without static cross-track imports."""
    module_name = (
        "src.whisper_track.infer_whisper"
        if spec.family == "whisper"
        else "src.artst_track.infer_artst"
    )
    mod = importlib.import_module(module_name)
    return mod.load_transcriber(
        checkpoint=checkpoint,
        model_name=spec.model_name,
        device=device,
        dtype=dtype,
        cache_dir=cache_dir,
        repetition_guard=False,
    )


def _expand_test_keys(test_keys: Sequence[str]) -> list[str]:
    expanded: list[str] = []
    for key in test_keys:
        if key == "all":
            for t in ALL_TEST_KEYS:
                if t not in expanded:
                    expanded.append(t)
        elif key in ALL_TEST_KEYS:
            if key not in expanded:
                expanded.append(key)
        else:
            raise ValueError(f"Unknown test_key {key!r}. Expected 'all' or one of {ALL_TEST_KEYS}.")
    return expanded


def _summary_json_path(
    results_root: PathLike,
    family: str,
    model_name: str,
    test_key: str,
    decoding_mode: str,
) -> Path:
    return Path(results_root) / family / model_name / f"{test_key}__{decoding_mode}.json"


def _prediction_jsonl_path(
    predictions_root: PathLike,
    model_name: str,
    test_key: str,
    decoding_mode: str,
) -> Path:
    return Path(predictions_root) / model_name / f"{test_key}__{decoding_mode}.jsonl"


def _prepare_eval_items(
    ds: Any,
    *,
    target_sr: int,
    max_eval_sec: float,
    normalizer: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Extract 16 kHz float32 waveforms with uniform ``max_eval_sec`` truncation."""
    max_samples = round(max_eval_sec * target_sr)
    items: list[dict[str, Any]] = []
    n_truncated = 0

    for idx in range(len(ds)):
        ex = ds[idx]
        arr, sr = load_and_resample(ex["audio"], target_sr=target_sr, mono=True)
        if len(arr) > max_samples:
            arr = arr[:max_samples]
            n_truncated += 1
        actual_dur = float(len(arr)) / float(sr) if sr > 0 else float(ex.get("duration_sec", 0.0))

        ref_raw = str(ex.get("reference_raw", ""))
        ref_norm = str(ex.get("reference_norm", ""))
        if not ref_norm and ref_raw:
            ref_norm = normalizer(ref_raw)

        items.append(
            {
                "array": arr,
                "sampling_rate": sr,
                "duration_sec": actual_dur,
                "sample_id": str(ex.get("sample_id", f"sample_{idx:06d}")),
                "dataset": str(ex.get("dataset", "")),
                "dialect": str(ex.get("dialect", "unknown")),
                "gender": str(ex.get("gender", "unknown")),
                "age": str(ex.get("age", "unknown")),
                "reference_raw": ref_raw,
                "reference_norm": ref_norm,
            }
        )

    return items, n_truncated


def _compute_per_dialect_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_dialect: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        dialect = str(rec.get("dialect", "unknown"))
        by_dialect.setdefault(dialect, []).append(rec)

    out: dict[str, dict[str, Any]] = {}
    for dialect in sorted(by_dialect):
        grp = by_dialect[dialect]
        score = score_records(grp, verify_normalization=False)
        out[dialect] = {
            "n_clips": len(grp),
            "wer": round(score.wer, 2),
            "cer": round(score.cer, 2),
        }
    return out


def run_benchmark(
    model_name: str,
    test_keys: Sequence[str],
    decoding_modes: Sequence[str],
    *,
    checkpoint_override: str | None = None,
    batch_size: int = 32,
    dtype: str = "bf16",
    device: str | None = None,
    max_samples: int | None = None,
    max_eval_sec: float = 30.0,
    resume: bool = True,
    results_root: PathLike = "results",
    predictions_root: PathLike | None = None,
    data_config_path: PathLike = "configs/data_config.yaml",
    cache_dir: str | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    transcriber: Transcriber | None = None,
) -> list[dict[str, Any]]:
    """Run controlled evaluation for one model across ``test_keys × decoding_modes``.

    Loads the ``Transcriber`` once, skips completed cells when ``resume=True``,
    truncates audio to ``max_eval_sec`` (30 s), writes JSONL predictions and summary JSONs (§2.4).
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model_name {model_name!r}. Choose from: {sorted(MODEL_REGISTRY)}"
        )
    spec = MODEL_REGISTRY[model_name]
    checkpoint = checkpoint_override or spec.checkpoint
    resolved_device = _resolve_device(device)
    resolved_pred_root = _resolve_predictions_root(predictions_root, data_config_path)

    tests = _expand_test_keys(test_keys)
    mode_specs = [parse_decoding_mode(m) for m in decoding_modes]

    summaries: list[dict[str, Any]] = []
    pending_by_test: dict[str, list[Any]] = {}

    for test_key in tests:
        for m_spec in mode_specs:
            s_path = _summary_json_path(results_root, spec.family, model_name, test_key, m_spec.name)
            if resume and s_path.exists():
                summaries.append(load_json(s_path))
            else:
                pending_by_test.setdefault(test_key, []).append(m_spec)

    if not pending_by_test:
        return summaries

    cfg = load_yaml_config(data_config_path)
    target_sr = int(cfg["audio"]["target_sampling_rate"])
    normalizer = get_normalizer(data_config_path)
    git_commit = _get_git_commit()
    gpu_name = _get_gpu_name(resolved_device)

    active_transcriber = transcriber
    if active_transcriber is None:
        active_transcriber = _load_model_transcriber(
            spec,
            checkpoint=checkpoint,
            device=resolved_device,
            dtype=dtype,
            cache_dir=cache_dir,
        )

    for test_key, pending_modes in pending_by_test.items():
        ds = load_test_dataset(
            test_key,
            config_path=str(data_config_path),
            cache_dir=cache_dir,
        )
        if max_samples is not None:
            ds = ds.select(range(min(int(max_samples), len(ds))))

        items, n_truncated = _prepare_eval_items(
            ds,
            target_sr=target_sr,
            max_eval_sec=max_eval_sec,
            normalizer=normalizer,
        )
        total_audio_sec = float(sum(item["duration_sec"] for item in items))
        audio_hours = total_audio_sec / 3600.0

        for m_spec in pending_modes:
            records: list[dict[str, Any]] = []
            total_infer_sec = 0.0

            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                arrays = [c["array"] for c in chunk]

                t0 = time.perf_counter()
                outputs = active_transcriber.transcribe_batch(
                    arrays,
                    sampling_rate=target_sr,
                    decoding_mode=m_spec.name,
                    num_beams=m_spec.num_beams,
                    repetition_guard=False,
                )
                elapsed = time.perf_counter() - t0

                if len(outputs) != len(chunk):
                    raise RuntimeError(
                        f"Transcriber returned {len(outputs)} outputs for batch of {len(chunk)}."
                    )

                fallback_lat = elapsed / max(len(chunk), 1)
                for item, out in zip(chunk, outputs):
                    pred_raw = str(out.get("text", ""))
                    pred_norm = normalizer(pred_raw)
                    lat = float(out.get("latency_sec", fallback_lat))
                    total_infer_sec += lat

                    records.append(
                        make_prediction_record(
                            sample_id=item["sample_id"],
                            dataset=item["dataset"] or test_key,
                            dialect=item["dialect"],
                            gender=item["gender"],
                            age=item["age"],
                            duration_sec=item["duration_sec"],
                            reference_raw=item["reference_raw"],
                            prediction_raw=pred_raw,
                            reference_norm=item["reference_norm"],
                            prediction_norm=pred_norm,
                            decoding_mode=m_spec.name,
                            inference_time_sec=lat,
                            model_name=model_name,
                        )
                    )

            pred_path = _prediction_jsonl_path(resolved_pred_root, model_name, test_key, m_spec.name)
            save_jsonl(records, pred_path)

            score = score_records(records, verify_normalization=True, normalize_fn=normalizer)
            stats = utterance_stats(
                [r["reference_norm"] for r in records],
                [r["prediction_norm"] for r in records],
            )
            wer_lo, wer_hi = bootstrap_ci(stats, metric="wer", n_boot=n_boot, seed=seed)
            cer_lo, cer_hi = bootstrap_ci(stats, metric="cer", n_boot=n_boot, seed=seed)

            n_clips = len(records)
            n_empty_pred = sum(1 for r in records if not r["prediction_norm"].strip())
            mean_latency = total_infer_sec / max(n_clips, 1)
            rtf = (total_infer_sec / total_audio_sec) if total_audio_sec > 0.0 else 0.0

            summary: dict[str, Any] = {
                "model_name": model_name,
                "family": spec.family,
                "train_hours": float(spec.train_hours),
                "test_key": test_key,
                "decoding_mode": m_spec.name,
                "n_clips": n_clips,
                "audio_hours": round(audio_hours, 4),
                "wer": round(score.wer, 2),
                "cer": round(score.cer, 2),
                "sub": int(score.words.substitutions),
                "del": int(score.words.deletions),
                "ins": int(score.words.insertions),
                "n_ref_words": int(score.words.ref_len),
                "n_ref_chars": int(score.chars.ref_len),
                "n_skipped_empty_ref": int(score.n_skipped_empty_ref),
                "wer_ci95": [round(wer_lo, 2), round(wer_hi, 2)],
                "cer_ci95": [round(cer_lo, 2), round(cer_hi, 2)],
                "n_empty_pred": int(n_empty_pred),
                "n_clips_truncated_30s": int(n_truncated),
                "mean_latency_sec_per_clip": round(mean_latency, 6),
                "rtf": round(rtf, 6),
                "batch_size": int(batch_size),
                "dtype": str(dtype),
                "gpu": gpu_name,
                "checkpoint": str(checkpoint),
                "git_commit": git_commit,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "per_dialect": _compute_per_dialect_summary(records),
            }

            s_path = _summary_json_path(results_root, spec.family, model_name, test_key, m_spec.name)
            save_json(summary, s_path)
            summaries.append(summary)

    return summaries


def _sync_cuda_if_needed(device: str) -> None:
    if not device.startswith("cuda"):
        return
    with contextlib.suppress(ImportError, RuntimeError):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


def run_latency_benchmark(
    model_name: str,
    *,
    test_key: str = "test_1_cv18",
    n_clips: int = 100,
    warmup: int = 5,
    decoding_modes: Sequence[str] = ("greedy", "beam_5"),
    checkpoint_override: str | None = None,
    dtype: str = "bf16",
    device: str | None = None,
    max_eval_sec: float = 30.0,
    results_root: PathLike = "results",
    data_config_path: PathLike = "configs/data_config.yaml",
    cache_dir: str | None = None,
    transcriber: Transcriber | None = None,
) -> dict[str, Any]:
    """Batch-size-1, GPU-warm, synchronize()-timed latency & RTF benchmark.

    Writes ``results/comparison/latency_{model_name}.json``.
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_name {model_name!r}.")
    spec = MODEL_REGISTRY[model_name]
    checkpoint = checkpoint_override or spec.checkpoint
    resolved_device = _resolve_device(device)

    cfg = load_yaml_config(data_config_path)
    target_sr = int(cfg["audio"]["target_sampling_rate"])
    normalizer = get_normalizer(data_config_path)

    ds = load_test_dataset(test_key, config_path=str(data_config_path), cache_dir=cache_dir)
    total_needed = min(len(ds), int(warmup) + int(n_clips))
    ds = ds.select(range(total_needed))
    items, _ = _prepare_eval_items(
        ds,
        target_sr=target_sr,
        max_eval_sec=max_eval_sec,
        normalizer=normalizer,
    )

    active_transcriber = transcriber
    if active_transcriber is None:
        active_transcriber = _load_model_transcriber(
            spec,
            checkpoint=checkpoint,
            device=resolved_device,
            dtype=dtype,
            cache_dir=cache_dir,
        )

    warmup_items = items[: min(int(warmup), len(items))]
    timed_items = items[min(int(warmup), len(items)) :]

    mode_results: dict[str, dict[str, Any]] = {}
    for raw_mode in decoding_modes:
        m_spec = parse_decoding_mode(raw_mode)

        for item in warmup_items:
            _sync_cuda_if_needed(resolved_device)
            active_transcriber.transcribe_batch(
                [item["array"]],
                sampling_rate=target_sr,
                decoding_mode=m_spec.name,
                num_beams=m_spec.num_beams,
                repetition_guard=False,
            )
            _sync_cuda_if_needed(resolved_device)

        latencies: list[float] = []
        audio_secs: list[float] = []
        for item in timed_items:
            _sync_cuda_if_needed(resolved_device)
            t0 = time.perf_counter()
            active_transcriber.transcribe_batch(
                [item["array"]],
                sampling_rate=target_sr,
                decoding_mode=m_spec.name,
                num_beams=m_spec.num_beams,
                repetition_guard=False,
            )
            _sync_cuda_if_needed(resolved_device)
            latencies.append(time.perf_counter() - t0)
            audio_secs.append(float(item["duration_sec"]))

        lat_arr = np.asarray(latencies, dtype=np.float64)
        tot_lat = float(lat_arr.sum()) if lat_arr.size else 0.0
        tot_aud = float(sum(audio_secs))
        mode_results[m_spec.name] = {
            "n_clips": len(latencies),
            "warmup": len(warmup_items),
            "mean_latency_sec": round(float(lat_arr.mean()), 6) if lat_arr.size else 0.0,
            "median_latency_sec": round(float(np.median(lat_arr)), 6) if lat_arr.size else 0.0,
            "p95_latency_sec": round(float(np.percentile(lat_arr, 95)), 6) if lat_arr.size else 0.0,
            "mean_audio_sec": round(tot_aud / max(len(audio_secs), 1), 4),
            "rtf": round(tot_lat / tot_aud, 6) if tot_aud > 0.0 else 0.0,
        }

    report: dict[str, Any] = {
        "model_name": model_name,
        "family": spec.family,
        "test_key": test_key,
        "batch_size": 1,
        "dtype": str(dtype),
        "gpu": _get_gpu_name(resolved_device),
        "checkpoint": str(checkpoint),
        "git_commit": _get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "modes": mode_results,
    }
    out_path = Path(results_root) / "comparison" / f"latency_{model_name}.json"
    save_json(report, out_path)
    return report


def default_required_matrix() -> dict[str, list[tuple[str, str, str]]]:
    """Return the required (model_name, test_key, decoding_mode) cells per tier (§3.2)."""
    all_models = list(MODEL_REGISTRY.keys())
    tier1 = [
        (m, t, "greedy")
        for m in all_models
        for t in ("test_1_cv18", "test_2_fleurs", "test_3_mgb3")
    ]
    tier2 = [(m, "test_4_casablanca", "greedy") for m in all_models]
    headline = ("whisper_small_0h", "whisper_small_full", "artst_zeroshot", "artst_full")
    tier3 = [
        (m, t, "beam_5")
        for m in headline
        for t in ("test_1_cv18", "test_2_fleurs", "test_3_mgb3")
    ] + [("artst_full", "test_1_cv18", "beam_10")]
    return {"tier_1": tier1, "tier_2": tier2, "tier_3": tier3}


def check_matrix(
    results_root: PathLike = "results",
    required: Mapping[str, Sequence[tuple[str, str, str]]] | None = None,
) -> pd.DataFrame:
    """Inspect completeness of the required (model × test × mode) benchmark matrix."""
    matrix_spec = required if required is not None else default_required_matrix()
    rows: list[dict[str, Any]] = []

    for tier, cells in matrix_spec.items():
        for model_name, test_key, decoding_mode in cells:
            family = MODEL_REGISTRY[model_name].family if model_name in MODEL_REGISTRY else "unknown"
            canonical_mode = parse_decoding_mode(decoding_mode).name
            path = _summary_json_path(results_root, family, model_name, test_key, canonical_mode)
            rows.append(
                {
                    "tier": tier,
                    "model_name": model_name,
                    "family": family,
                    "test_key": test_key,
                    "decoding_mode": canonical_mode,
                    "exists": path.exists(),
                    "path": str(path),
                }
            )

    return pd.DataFrame(rows)


AGGREGATE_COLUMNS: tuple[str, ...] = (
    "model_name",
    "family",
    "train_hours",
    "test_key",
    "decoding_mode",
    "wer",
    "cer",
    "sub",
    "del",
    "ins",
    "wer_ci_lo",
    "wer_ci_hi",
    "n_clips",
    "audio_hours",
    "mean_latency",
    "rtf",
    "cer_ci_lo",
    "cer_ci_hi",
    "n_ref_words",
    "n_empty_pred",
    "n_clips_truncated_30s",
)


def aggregate_results(
    results_root: PathLike = "results",
    out_csv: PathLike = "results/comparison/all_metrics.csv",
) -> pd.DataFrame:
    """Aggregate all per-cell benchmark JSON summaries into a long-format CSV."""
    root = Path(results_root)
    rows: list[dict[str, Any]] = []

    for family in ("whisper", "artst"):
        fam_dir = root / family
        if not fam_dir.exists():
            continue
        for json_path in sorted(fam_dir.glob("*/*__*.json")):
            data = load_json(json_path)
            if "wer" not in data or "test_key" not in data:
                continue
            wer_ci = data.get("wer_ci95", [np.nan, np.nan])
            cer_ci = data.get("cer_ci95", [np.nan, np.nan])
            rows.append(
                {
                    "model_name": data["model_name"],
                    "family": data.get("family", family),
                    "train_hours": float(data.get("train_hours", 0.0)),
                    "test_key": data["test_key"],
                    "decoding_mode": data["decoding_mode"],
                    "wer": float(data["wer"]),
                    "cer": float(data["cer"]),
                    "sub": int(data.get("sub", 0)),
                    "del": int(data.get("del", 0)),
                    "ins": int(data.get("ins", 0)),
                    "wer_ci_lo": float(wer_ci[0]) if len(wer_ci) >= 2 else np.nan,
                    "wer_ci_hi": float(wer_ci[1]) if len(wer_ci) >= 2 else np.nan,
                    "n_clips": int(data.get("n_clips", 0)),
                    "audio_hours": float(data.get("audio_hours", 0.0)),
                    "mean_latency": float(data.get("mean_latency_sec_per_clip", 0.0)),
                    "rtf": float(data.get("rtf", 0.0)),
                    "cer_ci_lo": float(cer_ci[0]) if len(cer_ci) >= 2 else np.nan,
                    "cer_ci_hi": float(cer_ci[1]) if len(cer_ci) >= 2 else np.nan,
                    "n_ref_words": int(data.get("n_ref_words", 0)),
                    "n_empty_pred": int(data.get("n_empty_pred", 0)),
                    "n_clips_truncated_30s": int(data.get("n_clips_truncated_30s", 0)),
                }
            )

    df = pd.DataFrame(rows, columns=list(AGGREGATE_COLUMNS))
    if not df.empty:
        df = df.sort_values(
            by=["family", "train_hours", "model_name", "test_key", "decoding_mode"]
        ).reset_index(drop=True)

    out_path = Path(out_csv)
    ensure_dir(out_path.parent)
    df.to_csv(out_path, index=False)
    return df


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unified Phase 2 Arabic ASR benchmark runner.")
    parser.add_argument("--model", type=str, default=None, choices=sorted(MODEL_REGISTRY.keys()))
    parser.add_argument("--tests", type=str, default="all", help="Comma-separated test keys or 'all'.")
    parser.add_argument("--modes", type=str, default="greedy", help="Comma-separated decoding modes.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-eval-sec", type=float, default=30.0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--results-root", type=str, default="results")
    parser.add_argument("--predictions-root", type=str, default=None)
    parser.add_argument("--data-config", type=str, default="configs/data_config.yaml")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--check-matrix", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--out-csv", type=str, default="results/comparison/all_metrics.csv")
    parser.add_argument("--latency", action="store_true")
    parser.add_argument("--n-clips", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args(argv)

    did_work = False

    if args.model is not None:
        did_work = True
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        if args.latency:
            test_key = args.tests.split(",")[0].strip()
            if test_key == "all":
                test_key = "test_1_cv18"
            report = run_latency_benchmark(
                args.model,
                test_key=test_key,
                n_clips=args.n_clips,
                warmup=args.warmup,
                decoding_modes=modes,
                checkpoint_override=args.checkpoint,
                dtype=args.dtype,
                device=args.device,
                max_eval_sec=args.max_eval_sec,
                results_root=args.results_root,
                data_config_path=args.data_config,
                cache_dir=args.cache_dir,
            )
            print(f"Latency benchmark saved for {args.model}: {report['modes']}")
        else:
            tests = [t.strip() for t in args.tests.split(",") if t.strip()]
            summaries = run_benchmark(
                args.model,
                tests,
                modes,
                checkpoint_override=args.checkpoint,
                batch_size=args.batch_size,
                dtype=args.dtype,
                device=args.device,
                max_samples=args.max_samples,
                max_eval_sec=args.max_eval_sec,
                resume=not args.no_resume,
                results_root=args.results_root,
                predictions_root=args.predictions_root,
                data_config_path=args.data_config,
                cache_dir=args.cache_dir,
            )
            for s in summaries:
                print(
                    f"[{s['model_name']}] {s['test_key']} ({s['decoding_mode']}): "
                    f"WER={s['wer']:.2f}% CER={s['cer']:.2f}% (n={s['n_clips']})"
                )

    if args.aggregate:
        did_work = True
        agg_df = aggregate_results(results_root=args.results_root, out_csv=args.out_csv)
        print(f"Aggregated {len(agg_df)} rows -> {args.out_csv}")

    if args.check_matrix:
        did_work = True
        mat = check_matrix(results_root=args.results_root)
        for tier, grp in mat.groupby("tier", sort=True):
            done = int(grp["exists"].sum())
            total = len(grp)
            print(f"{tier}: {done}/{total} complete")
        tier1_missing = mat.loc[(mat["tier"] == "tier_1") & (~mat["exists"])]
        if not tier1_missing.empty:
            print("Missing Tier-1 cells:", file=sys.stderr)
            for _, row in tier1_missing.iterrows():
                print(
                    f"  - {row['model_name']} | {row['test_key']} | {row['decoding_mode']}",
                    file=sys.stderr,
                )
            sys.exit(1)

    if not did_work:
        parser.print_help()


if __name__ == "__main__":
    main()

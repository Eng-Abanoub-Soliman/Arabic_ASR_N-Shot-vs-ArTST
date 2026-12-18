"""Shared ASR evaluation metrics (corpus WER/CER, edit counts, HF Trainer callback, bootstrap CIs).

Implements docs/PHASE2_PLAN.md (§2.5 & §3.2):
- Corpus-level WER and CER in percent (never mean of per-utterance WERs; may exceed 100%)
- CER counts spaces as characters (jiwer default)
- Empty normalized reference -> utterance skipped & counted in `n_skipped_empty_ref`
- Empty hypothesis -> all-deletion fast path without invoking jiwer
- Single bound normalizer via `src.common.inference_utils.get_normalizer`
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import jiwer
import numpy as np
import pandas as pd

from src.common.inference_utils import get_normalizer

PathLike = str | Path

UTTERANCE_STAT_COLUMNS: tuple[str, ...] = (
    "w_sub",
    "w_del",
    "w_ins",
    "w_hit",
    "w_ref",
    "c_sub",
    "c_del",
    "c_ins",
    "c_hit",
    "c_ref",
)


@dataclass(frozen=True)
class ErrorCounts:
    """Alignment error counts at either word or character granularity."""

    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_len: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.ref_len <= 0:
            return 0.0
        return (self.errors / self.ref_len) * 100.0


@dataclass
class ScoreResult:
    """Corpus-level WER and CER score bundle with detailed edit counts."""

    wer: float
    cer: float
    words: ErrorCounts
    chars: ErrorCounts
    n_utts: int
    n_skipped_empty_ref: int


def edit_counts_words(ref: str, hyp: str) -> ErrorCounts:
    """Compute word-level alignment counts (S, D, I, hits, ref_len).

    Fast path: when ``hyp.strip() == ""``, returns all-deletions without calling ``jiwer``.
    """
    ref_tokens = str(ref).split()
    n_ref = len(ref_tokens)
    hyp_str = str(hyp).strip()

    if n_ref == 0:
        n_hyp = len(hyp_str.split()) if hyp_str else 0
        return ErrorCounts(substitutions=0, deletions=0, insertions=n_hyp, hits=0, ref_len=0)

    if hyp_str == "":
        return ErrorCounts(substitutions=0, deletions=n_ref, insertions=0, hits=0, ref_len=n_ref)

    ref_clean = " ".join(ref_tokens)
    hyp_clean = " ".join(hyp_str.split())
    out = jiwer.process_words(ref_clean, hyp_clean)
    return ErrorCounts(
        substitutions=int(out.substitutions),
        deletions=int(out.deletions),
        insertions=int(out.insertions),
        hits=int(out.hits),
        ref_len=n_ref,
    )


def edit_counts_chars(ref: str, hyp: str) -> ErrorCounts:
    """Compute character-level alignment counts (spaces counted as characters).

    Fast path: when ``hyp.strip() == ""``, returns all-deletions without calling ``jiwer``.
    """
    ref_clean = str(ref).strip()
    n_ref = len(ref_clean)
    hyp_clean = str(hyp).strip()

    if n_ref == 0:
        return ErrorCounts(
            substitutions=0,
            deletions=0,
            insertions=len(hyp_clean),
            hits=0,
            ref_len=0,
        )

    if hyp_clean == "":
        return ErrorCounts(substitutions=0, deletions=n_ref, insertions=0, hits=0, ref_len=n_ref)

    out = jiwer.process_characters(ref_clean, hyp_clean)
    ref_len = int(out.hits + out.substitutions + out.deletions)
    return ErrorCounts(
        substitutions=int(out.substitutions),
        deletions=int(out.deletions),
        insertions=int(out.insertions),
        hits=int(out.hits),
        ref_len=ref_len,
    )


def utterance_stats(refs: Sequence[str], hyps: Sequence[str]) -> pd.DataFrame:
    """Compute per-utterance word & character edit counts.

    Empty references (``ref.strip() == ""``) are dropped from the returned DataFrame.
    Columns: ``w_sub, w_del, w_ins, w_hit, w_ref, c_sub, c_del, c_ins, c_hit, c_ref``.
    """
    if len(refs) != len(hyps):
        raise ValueError(f"refs and hyps length mismatch: {len(refs)} vs {len(hyps)}")

    rows: list[dict[str, int]] = []
    for ref, hyp in zip(refs, hyps):
        ref_str = "" if ref is None else str(ref)
        hyp_str = "" if hyp is None else str(hyp)
        if not ref_str.strip():
            continue
        w = edit_counts_words(ref_str, hyp_str)
        c = edit_counts_chars(ref_str, hyp_str)
        rows.append(
            {
                "w_sub": w.substitutions,
                "w_del": w.deletions,
                "w_ins": w.insertions,
                "w_hit": w.hits,
                "w_ref": w.ref_len,
                "c_sub": c.substitutions,
                "c_del": c.deletions,
                "c_ins": c.insertions,
                "c_hit": c.hits,
                "c_ref": c.ref_len,
            }
        )

    if not rows:
        return pd.DataFrame({col: pd.Series(dtype="int64") for col in UTTERANCE_STAT_COLUMNS})
    return pd.DataFrame(rows, columns=list(UTTERANCE_STAT_COLUMNS))


def compute_wer_cer(
    refs: Sequence[str],
    hyps: Sequence[str],
    *,
    normalize: bool = False,
    normalize_fn: Callable[[str], str] | None = None,
    data_config_path: PathLike = "configs/data_config.yaml",
) -> ScoreResult:
    """Compute corpus-level WER and CER (in percent) over paired references and hypotheses."""
    if len(refs) != len(hyps):
        raise ValueError(f"refs and hyps length mismatch: {len(refs)} vs {len(hyps)}")

    if normalize:
        norm = normalize_fn if normalize_fn is not None else get_normalizer(data_config_path)
        proc_refs = [norm("" if r is None else str(r)) for r in refs]
        proc_hyps = [norm("" if h is None else str(h)) for h in hyps]
    else:
        proc_refs = ["" if r is None else str(r) for r in refs]
        proc_hyps = ["" if h is None else str(h) for h in hyps]

    w_sub = w_del = w_ins = w_hit = w_ref = 0
    c_sub = c_del = c_ins = c_hit = c_ref = 0
    n_utts = 0
    n_skipped = 0

    for ref_str, hyp_str in zip(proc_refs, proc_hyps):
        if not ref_str.strip():
            n_skipped += 1
            continue
        w = edit_counts_words(ref_str, hyp_str)
        c = edit_counts_chars(ref_str, hyp_str)
        w_sub += w.substitutions
        w_del += w.deletions
        w_ins += w.insertions
        w_hit += w.hits
        w_ref += w.ref_len
        c_sub += c.substitutions
        c_del += c.deletions
        c_ins += c.insertions
        c_hit += c.hits
        c_ref += c.ref_len
        n_utts += 1

    words = ErrorCounts(
        substitutions=w_sub,
        deletions=w_del,
        insertions=w_ins,
        hits=w_hit,
        ref_len=w_ref,
    )
    chars = ErrorCounts(
        substitutions=c_sub,
        deletions=c_del,
        insertions=c_ins,
        hits=c_hit,
        ref_len=c_ref,
    )
    return ScoreResult(
        wer=words.rate,
        cer=chars.rate,
        words=words,
        chars=chars,
        n_utts=n_utts,
        n_skipped_empty_ref=n_skipped,
    )


def score_records(
    records: Sequence[Mapping[str, Any]],
    *,
    verify_normalization: bool = True,
    normalize_fn: Callable[[str], str] | None = None,
    data_config_path: PathLike = "configs/data_config.yaml",
) -> ScoreResult:
    """Score standardized prediction records on their ``*_norm`` fields.

    When ``verify_normalization=True``, verifies that ``normalize_fn(prediction_raw) ==
    prediction_norm`` and ``normalize_fn(reference_raw) == reference_norm`` for every record.
    """
    if verify_normalization:
        norm = normalize_fn if normalize_fn is not None else get_normalizer(data_config_path)
        for idx, rec in enumerate(records):
            sample_id = rec.get("sample_id", f"index={idx}")
            pred_raw = rec["prediction_raw"]
            pred_norm = rec["prediction_norm"]
            expected_pred = norm(pred_raw)
            if expected_pred != pred_norm:
                raise ValueError(
                    f"Normalization mismatch for prediction in record {sample_id}: "
                    f"expected {expected_pred!r}, found {pred_norm!r}"
                )

            ref_raw = rec["reference_raw"]
            ref_norm = rec["reference_norm"]
            expected_ref = norm(ref_raw)
            if expected_ref != ref_norm:
                raise ValueError(
                    f"Normalization mismatch for reference in record {sample_id}: "
                    f"expected {expected_ref!r}, found {ref_norm!r}"
                )

    refs = [rec["reference_norm"] for rec in records]
    hyps = [rec["prediction_norm"] for rec in records]
    return compute_wer_cer(refs, hyps, normalize=False)


def build_hf_compute_metrics(
    tokenizer: Any,
    *,
    normalize_fn: Callable[[str], str] | None = None,
    data_config_path: PathLike = "configs/data_config.yaml",
    label_pad_id: int = -100,
) -> Callable[[Any], dict[str, float]]:
    """Build a ``Seq2SeqTrainer`` ``compute_metrics`` callback returning ``{"wer", "cer"}`` in %.

    - Binds normalizer to ``data_config_path`` via :func:`get_normalizer` when ``normalize_fn``
      is ``None`` (never the module-level default normalizer).
    - Handles tuple ``pred.predictions`` (Whisper/SpeechT5 may return ``(generated_ids, extra)``).
    - Replaces ``label_pad_id`` with ``tokenizer.pad_token_id`` in BOTH ``label_ids`` and
      ``pred_ids`` before ``batch_decode(skip_special_tokens=True)``.
    """
    norm = normalize_fn if normalize_fn is not None else get_normalizer(data_config_path)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)
    if pad_token_id is None:
        pad_token_id = 0

    def compute_metrics(pred: Any) -> dict[str, float]:
        raw_preds = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        pred_ids = np.asarray(raw_preds).copy()
        label_ids = np.asarray(pred.label_ids).copy()

        if pred_ids.ndim == 3:
            pred_ids = np.argmax(pred_ids, axis=-1)

        pred_ids[pred_ids == label_pad_id] = pad_token_id
        label_ids[label_ids == label_pad_id] = pad_token_id

        pred_strs = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_strs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        pred_norm = [norm(s) for s in pred_strs]
        label_norm = [norm(s) for s in label_strs]

        score = compute_wer_cer(label_norm, pred_norm, normalize=False)
        return {"wer": float(score.wer), "cer": float(score.cer)}

    return compute_metrics


def _extract_metric_arrays(
    stats: pd.DataFrame,
    metric: Literal["wer", "cer"],
) -> tuple[np.ndarray, np.ndarray]:
    if metric == "wer":
        errs = (stats["w_sub"] + stats["w_del"] + stats["w_ins"]).to_numpy(dtype=np.float64)
        refs = stats["w_ref"].to_numpy(dtype=np.float64)
    elif metric == "cer":
        errs = (stats["c_sub"] + stats["c_del"] + stats["c_ins"]).to_numpy(dtype=np.float64)
        refs = stats["c_ref"].to_numpy(dtype=np.float64)
    else:
        raise ValueError(f"metric must be 'wer' or 'cer', got {metric!r}")
    return errs, refs


def _aggregate_by_cluster(
    errs: np.ndarray,
    refs: np.ndarray,
    cluster: Sequence[Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if cluster is None:
        return errs, refs
    if len(cluster) != len(errs):
        raise ValueError(f"cluster length {len(cluster)} does not match stats length {len(errs)}")
    if len(errs) == 0:
        return errs, refs
    codes, uniques = pd.factorize(pd.Series(list(cluster)), sort=True)
    k = len(uniques)
    unit_errs = np.bincount(codes, weights=errs, minlength=k).astype(np.float64)
    unit_refs = np.bincount(codes, weights=refs, minlength=k).astype(np.float64)
    return unit_errs, unit_refs


def _bootstrap_rates_chunked(
    unit_errs: np.ndarray,
    unit_refs: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    max_elements_per_chunk: int = 4_000_000,
) -> np.ndarray:
    m = len(unit_errs)
    chunk_size = max(1, min(n_boot, max_elements_per_chunk // max(m, 1)))
    rates = np.empty(n_boot, dtype=np.float64)
    pos = 0
    while pos < n_boot:
        b = min(chunk_size, n_boot - pos)
        idx = rng.integers(0, m, size=(b, m))
        b_errs = unit_errs[idx].sum(axis=1)
        b_refs = unit_refs[idx].sum(axis=1)
        rates[pos : pos + b] = np.where(b_refs > 0.0, (b_errs / b_refs) * 100.0, 0.0)
        pos += b
    return rates


def bootstrap_ci(
    stats: pd.DataFrame,
    metric: Literal["wer", "cer"] = "wer",
    n_boot: int = 1000,
    seed: int = 42,
    cluster: Sequence[Any] | None = None,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Vectorized percentile bootstrap CI over utterances or clusters (e.g. ``client_id``)."""
    errs, refs = _extract_metric_arrays(stats, metric)
    if len(errs) == 0 or float(refs.sum()) <= 0.0:
        return (0.0, 0.0)

    unit_errs, unit_refs = _aggregate_by_cluster(errs, refs, cluster)
    if len(unit_errs) == 0 or float(unit_refs.sum()) <= 0.0:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    boot_rates = _bootstrap_rates_chunked(unit_errs, unit_refs, n_boot=n_boot, rng=rng)
    lo = float(np.percentile(boot_rates, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_rates, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def paired_bootstrap(
    stats_a: pd.DataFrame,
    stats_b: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
    cluster: Sequence[Any] | None = None,
    metric: Literal["wer", "cer"] = "wer",
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap comparing system A vs system B using identical resampled units.

    Returns ``{"delta_wer": A - B, "ci_lo": ..., "ci_hi": ..., "p_a_better": ...}``.
    Negative ``delta_wer`` indicates system A has lower (better) WER than system B.
    """
    if len(stats_a) != len(stats_b):
        raise ValueError(
            f"stats_a and stats_b length mismatch: {len(stats_a)} vs {len(stats_b)}"
        )

    errs_a, refs_a = _extract_metric_arrays(stats_a, metric)
    errs_b, refs_b = _extract_metric_arrays(stats_b, metric)

    if len(errs_a) == 0 or float(refs_a.sum()) <= 0.0 or float(refs_b.sum()) <= 0.0:
        return {"delta_wer": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_a_better": 0.0}

    rate_a = (float(errs_a.sum()) / float(refs_a.sum())) * 100.0
    rate_b = (float(errs_b.sum()) / float(refs_b.sum())) * 100.0
    delta_point = rate_a - rate_b

    unit_errs_a, unit_refs_a = _aggregate_by_cluster(errs_a, refs_a, cluster)
    unit_errs_b, unit_refs_b = _aggregate_by_cluster(errs_b, refs_b, cluster)

    m = len(unit_errs_a)
    rng = np.random.default_rng(seed)
    max_elements = 4_000_000
    chunk_size = max(1, min(n_boot, max_elements // max(m, 1)))

    deltas = np.empty(n_boot, dtype=np.float64)
    a_better_count = 0
    pos = 0
    while pos < n_boot:
        b = min(chunk_size, n_boot - pos)
        idx = rng.integers(0, m, size=(b, m))
        ba_errs = unit_errs_a[idx].sum(axis=1)
        ba_refs = unit_refs_a[idx].sum(axis=1)
        bb_errs = unit_errs_b[idx].sum(axis=1)
        bb_refs = unit_refs_b[idx].sum(axis=1)

        ba_rate = np.where(ba_refs > 0.0, (ba_errs / ba_refs) * 100.0, 0.0)
        bb_rate = np.where(bb_refs > 0.0, (bb_errs / bb_refs) * 100.0, 0.0)
        deltas[pos : pos + b] = ba_rate - bb_rate
        a_better_count += int(np.sum(ba_rate < bb_rate))
        pos += b

    ci_lo = float(np.percentile(deltas, 100.0 * (alpha / 2.0)))
    ci_hi = float(np.percentile(deltas, 100.0 * (1.0 - alpha / 2.0)))
    p_a_better = float(a_better_count) / float(n_boot)

    return {
        "delta_wer": float(delta_point),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_a_better": p_a_better,
    }

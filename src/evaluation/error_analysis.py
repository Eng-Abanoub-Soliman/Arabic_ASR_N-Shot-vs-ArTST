"""Error analysis, fairness, prompt-overlap, and hallucination diagnostics.

Implements docs/PHASE2_PLAN.md (§3.2):
- Schema-validated JSONL prediction loading
- Generic grouped WER/CER + bootstrap CI breakdown
- Dialect & length-bucket breakdowns
- Test-1 speaker-clustered fairness breakdown preserving ACTUAL manifest demographic labels
  (male_masculine, female_feminine, unknown; teens, twenties, thirties, fourties, ...)
- Test-1 seen vs unseen prompt breakdown against Full train manifest
- Hallucination & repetition-loop report
- Word- and character-level substitution confusion matrices
- Best/worst qualitative sample extraction
- Sentence overlap report and full report writer
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import pandas as pd

from src.common.io_utils import ensure_dir, load_jsonl, save_json
from src.evaluation.metrics import (
    bootstrap_ci,
    edit_counts_words,
    utterance_stats,
)

PathLike = str | Path

REQUIRED_PREDICTION_KEYS: tuple[str, ...] = (
    "sample_id",
    "dataset",
    "dialect",
    "gender",
    "age",
    "duration_sec",
    "reference_raw",
    "prediction_raw",
    "reference_norm",
    "prediction_norm",
    "decoding_mode",
    "inference_time_sec",
    "model_name",
)

BREAKDOWN_COLUMNS: tuple[str, ...] = (
    "group",
    "n_clips",
    "hours",
    "n_ref_words",
    "wer",
    "cer",
    "wer_ci_lo",
    "wer_ci_hi",
    "sub",
    "del",
    "ins",
    "small_group_flag",
)


def load_predictions(path: PathLike) -> pd.DataFrame:
    """Load a standardized prediction JSONL into a DataFrame and validate required schema keys."""
    records = load_jsonl(path)
    if not records:
        return pd.DataFrame(columns=list(REQUIRED_PREDICTION_KEYS))

    df = pd.DataFrame(records)
    missing = [k for k in REQUIRED_PREDICTION_KEYS if k not in df.columns]
    if missing:
        raise ValueError(f"Prediction file {path} is missing required keys: {missing}")

    for text_col in ("reference_raw", "prediction_raw", "reference_norm", "prediction_norm"):
        df[text_col] = df[text_col].fillna("").astype(str)
    for meta_col in ("sample_id", "dataset", "dialect", "gender", "age", "decoding_mode", "model_name"):
        df[meta_col] = df[meta_col].fillna("unknown").astype(str)
    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce").fillna(0.0).astype(float)
    df["inference_time_sec"] = (
        pd.to_numeric(df["inference_time_sec"], errors="coerce").fillna(0.0).astype(float)
    )
    return df


def _score_group_df(
    grp: pd.DataFrame,
    group_label: str,
    *,
    min_group_size: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
    cluster_col: str | None = None,
) -> dict[str, Any]:
    n_clips = len(grp)
    hours = float(grp["duration_sec"].sum()) / 3600.0 if "duration_sec" in grp.columns else 0.0

    refs = grp["reference_norm"].fillna("").astype(str).tolist()
    hyps = grp["prediction_norm"].fillna("").astype(str).tolist()

    non_empty_mask = [bool(r.strip()) for r in refs]
    valid_refs = [r for r, keep in zip(refs, non_empty_mask) if keep]
    valid_hyps = [h for h, keep in zip(hyps, non_empty_mask) if keep]

    stats = utterance_stats(valid_refs, valid_hyps)
    w_sub = int(stats["w_sub"].sum())
    w_del = int(stats["w_del"].sum())
    w_ins = int(stats["w_ins"].sum())
    w_ref = int(stats["w_ref"].sum())
    c_err = int((stats["c_sub"] + stats["c_del"] + stats["c_ins"]).sum())
    c_ref = int(stats["c_ref"].sum())

    wer = ((w_sub + w_del + w_ins) / w_ref * 100.0) if w_ref > 0 else 0.0
    cer = (c_err / c_ref * 100.0) if c_ref > 0 else 0.0

    cluster_vals: Sequence[Any] | None = None
    if cluster_col is not None and cluster_col in grp.columns:
        raw_clusters = grp[cluster_col].tolist()
        cluster_vals = [c for c, keep in zip(raw_clusters, non_empty_mask) if keep]

    wer_ci_lo, wer_ci_hi = bootstrap_ci(
        stats,
        metric="wer",
        n_boot=n_boot,
        seed=seed,
        cluster=cluster_vals,
    )

    return {
        "group": str(group_label),
        "n_clips": n_clips,
        "hours": round(hours, 4),
        "n_ref_words": w_ref,
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "wer_ci_lo": round(wer_ci_lo, 4),
        "wer_ci_hi": round(wer_ci_hi, 4),
        "sub": w_sub,
        "del": w_del,
        "ins": w_ins,
        "small_group_flag": bool(n_clips < min_group_size),
    }


def breakdown_by(
    df: pd.DataFrame,
    group_col: str,
    *,
    min_group_size: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
    cluster_col: str | None = None,
    group_order: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute per-group WER/CER, bootstrap CIs, S/D/I counts, and small-group flags.

    Small groups (``n_clips < min_group_size``) are always kept and flagged, never silently dropped.
    """
    if group_col not in df.columns:
        raise ValueError(f"Column {group_col!r} not found in predictions DataFrame.")

    if df.empty:
        return pd.DataFrame(columns=list(BREAKDOWN_COLUMNS))

    work = df.copy()
    work[group_col] = work[group_col].fillna("unknown").astype(str)

    if group_order is not None:
        present = set(work[group_col].unique())
        ordered_groups = [g for g in group_order if g in present]
        extras = sorted(present - set(ordered_groups))
        groups = ordered_groups + extras
    else:
        groups = sorted(work[group_col].unique())

    rows = [
        _score_group_df(
            work.loc[work[group_col] == grp_val],
            grp_val,
            min_group_size=min_group_size,
            n_boot=n_boot,
            seed=seed,
            cluster_col=cluster_col,
        )
        for grp_val in groups
    ]
    return pd.DataFrame(rows, columns=list(BREAKDOWN_COLUMNS))


def dialect_breakdown(
    df: pd.DataFrame,
    *,
    min_group_size: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Break down WER/CER by ``dialect`` (Test 4 countries, Test 2, Test 3, Test 1)."""
    return breakdown_by(
        df,
        group_col="dialect",
        min_group_size=min_group_size,
        n_boot=n_boot,
        seed=seed,
    )


def fairness_breakdown_t1(
    df: pd.DataFrame,
    test_manifest_csv: PathLike = "results/manifests/cv18_test.csv",
    *,
    min_group_size: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Compute Test-1 fairness breakdowns by actual manifest ``gender`` and ``age`` labels.

    Joins ``client_id`` (plus actual manifest ``gender`` and ``age`` labels without remapping:
    ``male_masculine``, ``female_feminine``, ``unknown``; ``teens``, ``twenties``, ``thirties``,
    ``fourties``, ``fifties``, ``sixties``, ``nineties``, ``unknown``), adds ``n_speakers`` per
    group, and computes speaker-clustered bootstrap CIs.
    """
    manifest = pd.read_csv(test_manifest_csv)
    join_cols = [c for c in ("sample_id", "client_id", "gender", "age") if c in manifest.columns]
    if "sample_id" not in join_cols or "client_id" not in join_cols:
        raise ValueError(
            f"Test manifest {test_manifest_csv} must contain 'sample_id' and 'client_id' columns."
        )

    merged = df.merge(
        manifest[join_cols].drop_duplicates(subset=["sample_id"]),
        on="sample_id",
        how="left",
        suffixes=("", "_manifest"),
    )

    # Prefer actual manifest demographic labels whenever available (no remapping!)
    for col in ("gender", "age"):
        manifest_col = f"{col}_manifest"
        if manifest_col in merged.columns:
            merged[col] = merged[manifest_col].fillna(merged[col]).fillna("unknown").astype(str)
            merged = merged.drop(columns=[manifest_col])

    merged["client_id"] = merged["client_id"].fillna(merged["sample_id"]).astype(str)

    results: dict[str, pd.DataFrame] = {}
    age_order = [
        "teens",
        "twenties",
        "thirties",
        "fourties",
        "fifties",
        "sixties",
        "seventies",
        "eighties",
        "nineties",
        "unknown",
    ]
    gender_order = ["female_feminine", "male_masculine", "unknown"]

    for col, order in (("gender", gender_order), ("age", age_order)):
        table = breakdown_by(
            merged,
            group_col=col,
            min_group_size=min_group_size,
            n_boot=n_boot,
            seed=seed,
            cluster_col="client_id",
            group_order=order,
        )
        speaker_counts = (
            merged.groupby(col)["client_id"].nunique().to_dict() if not merged.empty else {}
        )
        table.insert(2, "n_speakers", [int(speaker_counts.get(g, 0)) for g in table["group"]])
        results[col] = table

    return results


def seen_unseen_breakdown(
    df: pd.DataFrame,
    train_manifest_csv: PathLike = "results/manifests/cv18_train_full.csv",
    eval_manifest_csv: PathLike = "results/manifests/cv18_test.csv",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Partition Test-1 clips by whether ``reference_norm`` appears in Full train manifest.

    Returns a DataFrame with rows ``seen``, ``unseen``, and ``all`` containing ``n_clips``,
    ``pct_clips``, ``hours``, ``n_ref_words``, ``wer``, ``cer``, ``wer_ci_lo``, ``wer_ci_hi``,
    ``cer_ci_lo``, ``cer_ci_hi``, ``sub``, ``del``, ``ins``.
    """
    train_df = pd.read_csv(train_manifest_csv)
    if "reference_norm" not in train_df.columns:
        raise ValueError(f"Train manifest {train_manifest_csv} missing 'reference_norm' column.")

    train_prompts = set(train_df["reference_norm"].dropna().astype(str).str.strip()) - {""}

    work = df.copy()
    cluster_col: str | None = None
    eval_path = Path(eval_manifest_csv) if eval_manifest_csv is not None else None
    if eval_path is not None and eval_path.exists():
        eval_manifest = pd.read_csv(eval_path)
        if "sample_id" in eval_manifest.columns and "client_id" in eval_manifest.columns:
            work = work.merge(
                eval_manifest[["sample_id", "client_id"]].drop_duplicates(subset=["sample_id"]),
                on="sample_id",
                how="left",
            )
            if work["client_id"].notna().all():
                cluster_col = "client_id"
            else:
                work = work.drop(columns=["client_id"])

    norm_series = work["reference_norm"].fillna("").astype(str).str.strip()
    work["_prompt_seen"] = np.where(norm_series.isin(train_prompts), "seen", "unseen")

    total_clips = max(len(work), 1)
    out_rows: list[dict[str, Any]] = []

    for label, sub_df in (
        ("seen", work.loc[work["_prompt_seen"] == "seen"]),
        ("unseen", work.loc[work["_prompt_seen"] == "unseen"]),
        ("all", work),
    ):
        row = _score_group_df(
            sub_df,
            label,
            min_group_size=1,
            n_boot=n_boot,
            seed=seed,
            cluster_col=cluster_col,
        )
        # Also compute CER CI for completeness
        refs = sub_df["reference_norm"].fillna("").astype(str).tolist()
        hyps = sub_df["prediction_norm"].fillna("").astype(str).tolist()
        non_empty = [bool(r.strip()) for r in refs]
        stats = utterance_stats(
            [r for r, k in zip(refs, non_empty) if k],
            [h for h, k in zip(hyps, non_empty) if k],
        )
        clusters = (
            [c for c, k in zip(sub_df[cluster_col].tolist(), non_empty) if k]
            if cluster_col is not None
            else None
        )
        cer_lo, cer_hi = bootstrap_ci(stats, metric="cer", n_boot=n_boot, seed=seed, cluster=clusters)

        out_rows.append(
            {
                "group": label,
                "n_clips": row["n_clips"],
                "pct_clips": round((row["n_clips"] / total_clips) * 100.0, 2) if len(work) else 0.0,
                "hours": row["hours"],
                "n_ref_words": row["n_ref_words"],
                "wer": row["wer"],
                "cer": row["cer"],
                "wer_ci_lo": row["wer_ci_lo"],
                "wer_ci_hi": row["wer_ci_hi"],
                "cer_ci_lo": round(cer_lo, 4),
                "cer_ci_hi": round(cer_hi, 4),
                "sub": row["sub"],
                "del": row["del"],
                "ins": row["ins"],
            }
        )

    return pd.DataFrame(out_rows)


def length_bucket_breakdown(
    df: pd.DataFrame,
    edges_sec: Sequence[float] = (1, 3, 5, 8, 15, 30),
    *,
    min_group_size: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Break down WER/CER across clip-duration buckets defined by ``edges_sec``."""
    edges = sorted(float(e) for e in edges_sec)
    if len(edges) < 2:
        raise ValueError("edges_sec must contain at least two boundaries.")

    if df.empty:
        return pd.DataFrame(columns=list(BREAKDOWN_COLUMNS))

    bins = [-np.inf] + edges + [np.inf]
    labels = [f"<{edges[0]:g}s"]
    for lo, hi in itertools.pairwise(edges):
        labels.append(f"{lo:g}-{hi:g}s")
    labels.append(f">{edges[-1]:g}s")

    work = df.copy()
    work["_length_bucket"] = pd.cut(
        work["duration_sec"].astype(float),
        bins=bins,
        labels=labels,
        right=True,
    ).astype(str)

    return breakdown_by(
        work,
        group_col="_length_bucket",
        min_group_size=min_group_size,
        n_boot=n_boot,
        seed=seed,
        group_order=labels,
    )


def _has_repeated_ngram_loop(tokens: Sequence[str], ngram: int, min_repeats: int) -> bool:
    """Return True if any n-gram repeats consecutively at least ``min_repeats`` times."""
    n_tokens = len(tokens)
    if ngram <= 0 or min_repeats <= 1 or n_tokens < ngram * min_repeats:
        return False
    for i in range(n_tokens - ngram * min_repeats + 1):
        unit = tokens[i : i + ngram]
        if all(
            tokens[i + r * ngram : i + (r + 1) * ngram] == unit for r in range(1, min_repeats)
        ):
            return True
    return False


def hallucination_report(
    df: pd.DataFrame,
    len_ratio: float = 3.0,
    ngram: int = 3,
    min_repeats: int = 3,
) -> dict[str, Any]:
    """Compute hallucination & failure-mode rates over prediction records.

    Tracks:
    - ``hyp_words > len_ratio * ref_words``
    - Consecutive repeated ``ngram``-gram loops (``>= min_repeats`` consecutive occurrences)
    - Per-clip WER > 100%
    - Empty predictions
    """
    n_clips = len(df)
    if n_clips == 0:
        return {
            "n_clips": 0,
            "n_empty_pred": 0,
            "empty_pred_rate": 0.0,
            "n_len_ratio_exceeded": 0,
            "len_ratio_rate": 0.0,
            "n_repeated_ngram": 0,
            "repeated_ngram_rate": 0.0,
            "n_wer_over_100": 0,
            "wer_over_100_rate": 0.0,
            "len_ratio_threshold": float(len_ratio),
            "ngram": int(ngram),
            "min_repeats": int(min_repeats),
        }

    n_empty = 0
    n_len_ratio = 0
    n_repeat = 0
    n_wer_over_100 = 0

    refs = df["reference_norm"].fillna("").astype(str).tolist()
    hyps = df["prediction_norm"].fillna("").astype(str).tolist()

    for ref_s, hyp_s in zip(refs, hyps):
        ref_words = ref_s.split()
        hyp_words = hyp_s.split()
        if not hyp_words:
            n_empty += 1
        if ref_words and len(hyp_words) > len_ratio * len(ref_words):
            n_len_ratio += 1
        if _has_repeated_ngram_loop(hyp_words, ngram=ngram, min_repeats=min_repeats):
            n_repeat += 1
        if ref_words and edit_counts_words(ref_s, hyp_s).rate > 100.0:
            n_wer_over_100 += 1

    return {
        "n_clips": n_clips,
        "n_empty_pred": n_empty,
        "empty_pred_rate": round((n_empty / n_clips) * 100.0, 4),
        "n_len_ratio_exceeded": n_len_ratio,
        "len_ratio_rate": round((n_len_ratio / n_clips) * 100.0, 4),
        "n_repeated_ngram": n_repeat,
        "repeated_ngram_rate": round((n_repeat / n_clips) * 100.0, 4),
        "n_wer_over_100": n_wer_over_100,
        "wer_over_100_rate": round((n_wer_over_100 / n_clips) * 100.0, 4),
        "len_ratio_threshold": float(len_ratio),
        "ngram": int(ngram),
        "min_repeats": int(min_repeats),
    }


def substitution_confusions(
    df: pd.DataFrame,
    top_k: int = 25,
) -> dict[str, pd.DataFrame]:
    """Extract top-k word-level and character-level substitution pairs (e.g. ة/ه, ظ/ض)."""
    word_counter: Counter[tuple[str, str]] = Counter()
    char_counter: Counter[tuple[str, str]] = Counter()

    refs = df["reference_norm"].fillna("").astype(str).tolist()
    hyps = df["prediction_norm"].fillna("").astype(str).tolist()

    for ref_s, hyp_s in zip(refs, hyps):
        ref_clean = " ".join(ref_s.split())
        hyp_clean = " ".join(hyp_s.split())
        if not ref_clean or not hyp_clean:
            continue

        w_out = jiwer.process_words(ref_clean, hyp_clean)
        ref_words = w_out.references[0]
        hyp_words = w_out.hypotheses[0]
        for chunk in w_out.alignments[0]:
            if chunk.type != "substitute":
                continue
            r_slice = ref_words[chunk.ref_start_idx : chunk.ref_end_idx]
            h_slice = hyp_words[chunk.hyp_start_idx : chunk.hyp_end_idx]
            if len(r_slice) == len(h_slice):
                for rw, hw in zip(r_slice, h_slice):
                    word_counter[(rw, hw)] += 1
            else:
                word_counter[(" ".join(r_slice), " ".join(h_slice))] += 1

        c_out = jiwer.process_characters(ref_clean, hyp_clean)
        ref_chars = c_out.references[0]
        hyp_chars = c_out.hypotheses[0]
        for chunk in c_out.alignments[0]:
            if chunk.type != "substitute":
                continue
            r_slice = ref_chars[chunk.ref_start_idx : chunk.ref_end_idx]
            h_slice = hyp_chars[chunk.hyp_start_idx : chunk.hyp_end_idx]
            if len(r_slice) == len(h_slice):
                for rc, hc in zip(r_slice, h_slice):
                    char_counter[(rc, hc)] += 1
            else:
                char_counter[("".join(r_slice), "".join(h_slice))] += 1

    def _to_df(counter: Counter[tuple[str, str]]) -> pd.DataFrame:
        top = counter.most_common(top_k)
        if not top:
            return pd.DataFrame(columns=["ref", "hyp", "count"])
        return pd.DataFrame(
            [{"ref": r, "hyp": h, "count": int(cnt)} for (r, h), cnt in top]
        )

    return {"word": _to_df(word_counter), "char": _to_df(char_counter)}


def best_worst_samples(
    df: pd.DataFrame,
    k: int = 20,
    min_ref_words: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(best_k, worst_k)`` samples ranked by per-clip WER (filtering short refs)."""
    if df.empty:
        empty = pd.DataFrame(columns=list(df.columns) + ["n_ref_words", "clip_wer", "clip_cer"])
        return empty.copy(), empty.copy()

    work = df.copy()
    refs = work["reference_norm"].fillna("").astype(str).tolist()
    hyps = work["prediction_norm"].fillna("").astype(str).tolist()

    n_ref_words_list: list[int] = []
    clip_wers: list[float] = []
    clip_cers: list[float] = []

    for r, h in zip(refs, hyps):
        w = edit_counts_words(r, h)
        n_ref_words_list.append(w.ref_len)
        clip_wers.append(round(w.rate, 4))
        c_stats = utterance_stats([r], [h])
        if len(c_stats) == 1 and int(c_stats["c_ref"].iloc[0]) > 0:
            c_err = int(
                c_stats["c_sub"].iloc[0] + c_stats["c_del"].iloc[0] + c_stats["c_ins"].iloc[0]
            )
            clip_cers.append(round((c_err / int(c_stats["c_ref"].iloc[0])) * 100.0, 4))
        else:
            clip_cers.append(0.0)

    work["n_ref_words"] = n_ref_words_list
    work["clip_wer"] = clip_wers
    work["clip_cer"] = clip_cers

    eligible = work.loc[work["n_ref_words"] >= min_ref_words]
    best = (
        eligible.sort_values(
            by=["clip_wer", "clip_cer", "n_ref_words"],
            ascending=[True, True, False],
        )
        .head(k)
        .reset_index(drop=True)
    )
    worst = (
        eligible.sort_values(
            by=["clip_wer", "clip_cer", "n_ref_words"],
            ascending=[False, False, False],
        )
        .head(k)
        .reset_index(drop=True)
    )
    return best, worst


def sentence_overlap_report(
    train_manifest_csv: PathLike,
    eval_manifest_csv: PathLike,
) -> dict[str, Any]:
    """Compute exact normalized prompt overlap between train and eval manifests."""
    train_df = pd.read_csv(train_manifest_csv)
    eval_df = pd.read_csv(eval_manifest_csv)

    train_prompts = set(train_df["reference_norm"].dropna().astype(str).str.strip()) - {""}
    eval_series = eval_df["reference_norm"].dropna().astype(str).str.strip()
    eval_non_empty = eval_series[eval_series != ""]

    n_eval = len(eval_non_empty)
    n_overlapping = int(eval_non_empty.isin(train_prompts).sum())
    pct_overlap = round((n_overlapping / n_eval) * 100.0, 4) if n_eval > 0 else 0.0

    return {
        "n_eval_sentences": n_eval,
        "n_overlapping": n_overlapping,
        "pct_overlap": pct_overlap,
    }


def write_error_report(
    pred_jsonl: PathLike,
    out_dir: PathLike,
    test_manifest_csv: PathLike | None = None,
    train_manifest_csv: PathLike | None = None,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Path]:
    """Run the full error-analysis suite on a prediction JSONL and save CSV/JSON artifacts."""
    out_root = ensure_dir(out_dir)
    df = load_predictions(pred_jsonl)
    written: dict[str, Path] = {}

    dialect_path = out_root / "dialect_breakdown.csv"
    dialect_breakdown(df, n_boot=n_boot, seed=seed).to_csv(dialect_path, index=False)
    written["dialect_breakdown"] = dialect_path

    length_path = out_root / "length_breakdown.csv"
    length_bucket_breakdown(df, n_boot=n_boot, seed=seed).to_csv(length_path, index=False)
    written["length_breakdown"] = length_path

    halluc_path = out_root / "hallucination_report.json"
    save_json(hallucination_report(df), halluc_path)
    written["hallucination_report"] = halluc_path

    confusions = substitution_confusions(df)
    word_conf_path = out_root / "word_confusions.csv"
    char_conf_path = out_root / "char_confusions.csv"
    confusions["word"].to_csv(word_conf_path, index=False)
    confusions["char"].to_csv(char_conf_path, index=False)
    written["word_confusions"] = word_conf_path
    written["char_confusions"] = char_conf_path

    best_df, worst_df = best_worst_samples(df)
    best_path = out_root / "best_samples.csv"
    worst_path = out_root / "worst_samples.csv"
    best_df.to_csv(best_path, index=False)
    worst_df.to_csv(worst_path, index=False)
    written["best_samples"] = best_path
    written["worst_samples"] = worst_path

    if test_manifest_csv is not None and Path(test_manifest_csv).exists():
        fair = fairness_breakdown_t1(df, test_manifest_csv, n_boot=n_boot, seed=seed)
        gender_path = out_root / "fairness_gender.csv"
        age_path = out_root / "fairness_age.csv"
        fair["gender"].to_csv(gender_path, index=False)
        fair["age"].to_csv(age_path, index=False)
        written["fairness_gender"] = gender_path
        written["fairness_age"] = age_path

        resolved_train = (
            Path(train_manifest_csv)
            if train_manifest_csv is not None
            else Path("results/manifests/cv18_train_full.csv")
        )
        if resolved_train.exists():
            seen_df = seen_unseen_breakdown(
                df,
                train_manifest_csv=resolved_train,
                eval_manifest_csv=test_manifest_csv,
                n_boot=n_boot,
                seed=seed,
            )
            seen_path = out_root / "seen_unseen_breakdown.csv"
            seen_df.to_csv(seen_path, index=False)
            written["seen_unseen_breakdown"] = seen_path

    return written

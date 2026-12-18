"""Shared dataset builder & manifest manager for Track A (Whisper) and Track B (ArTST).

Implements docs/DATA_CONTRACT.md:
- Loads MohamedRashad/common-voice-18-arabic (train, validation, test) directly in Colab
- Filters clips to [1.0, 15.0] sec with valid normalized Arabic text
- Enforces zero speaker (client_id) overlap between train, validation, and test
- Produces locked deterministic CSV manifests:
    - cv18_train_full.csv (~25-30h filtered)
    - cv18_train_1h.csv, 2h, 4h, 8h, 16h (nested deterministic N-shot slices)
    - cv18_val.csv (validation)
    - cv18_test.csv (Test 1: In-Domain MSA + gender/age metadata)
- Provides unified test loaders for Test 1 (CV-18), Test 2 (FLEURS ar_eg),
  Test 3 (MGB-3 Egyptian), and Test 4 (Casablanca 8 dialects).

CLI usage (run once in Colab Pro):
    python -m src.common.dataset_builder --config configs/data_config.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from datasets import Audio, Dataset, concatenate_datasets, load_dataset
from tqdm.auto import tqdm

from src.common.audio_utils import get_audio_duration_fast, is_valid_duration
from src.common.io_utils import ensure_dir, load_yaml_config, save_json, set_global_seed
from src.common.text_normalizer import ArabicNormalizerConfig, ArabicTextNormalizer


def _clean_metadata_value(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unknown"
    s = str(val).strip()
    return s if s else "unknown"


def _scan_cv18_split(
    hf_repo: str,
    hf_split: str,
    text_col: str,
    audio_col: str,
    speaker_col: str,
    dialect_label: str,
    normalizer: ArabicTextNormalizer,
    min_dur: float,
    max_dur: float,
    cache_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Scan a Common Voice 18 split using decode=False for fast, low-RAM duration filtering."""
    ds = load_dataset(hf_repo, split=hf_split, cache_dir=cache_dir)
    ds = ds.cast_column(audio_col, Audio(decode=False))

    rows: List[Dict[str, Any]] = []
    for idx, example in enumerate(tqdm(ds, desc=f"Scanning {hf_repo}[{hf_split}]")):
        raw_text = example.get(text_col, "")
        norm_text = normalizer.normalize(raw_text)
        if len(norm_text) < normalizer.config.min_chars_after_norm:
            continue

        dur = get_audio_duration_fast(example[audio_col])
        if not is_valid_duration(dur, min_sec=min_dur, max_sec=max_dur):
            continue

        rows.append(
            {
                "hf_index": idx,
                "sample_id": f"cv18_{hf_split}_{idx:06d}",
                "dataset": f"cv18_{hf_split}",
                "hf_split": hf_split,
                "client_id": _clean_metadata_value(example.get(speaker_col)),
                "dialect": dialect_label,
                "gender": _clean_metadata_value(example.get("gender")),
                "age": _clean_metadata_value(example.get("age")),
                "accent": _clean_metadata_value(example.get("accent")),
                "duration_sec": round(dur, 4),
                "reference_raw": str(raw_text).strip(),
                "reference_norm": norm_text,
            }
        )

    return pd.DataFrame(rows)


def slice_manifest_by_hours(
    df: pd.DataFrame,
    target_hours: Optional[float],
    seed: int = 42,
    already_shuffled: bool = False,
) -> pd.DataFrame:
    """Deterministically select clips whose cumulative duration reaches target_hours."""
    if df.empty:
        return df.copy()

    work = df if already_shuffled else df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if target_hours is None:
        return work.reset_index(drop=True)

    target_sec = float(target_hours) * 3600.0
    cum_sec = work["duration_sec"].cumsum()
    keep_mask = cum_sec <= target_sec
    if not keep_mask.any():
        return work.iloc[:1].reset_index(drop=True)
    return work.loc[keep_mask].reset_index(drop=True)


def check_speaker_disjoint(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    speaker_col: str = "client_id",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Ensure zero speaker overlap between train and held-out (val/test) splits.

    If any overlap exists, overlapping speakers are removed from train_df so val/test
    remain untouched official benchmarks.
    """
    val_speakers: Set[str] = set(val_df[speaker_col].dropna()) - {"unknown"}
    test_speakers: Set[str] = set(test_df[speaker_col].dropna()) - {"unknown"}
    train_speakers: Set[str] = set(train_df[speaker_col].dropna()) - {"unknown"}

    overlap_train_val = train_speakers & val_speakers
    overlap_train_test = train_speakers & test_speakers
    overlap_val_test = val_speakers & test_speakers

    leak_speakers = overlap_train_val | overlap_train_test
    dropped_rows = 0
    clean_train = train_df
    if leak_speakers:
        mask = ~train_df[speaker_col].isin(leak_speakers)
        dropped_rows = int((~mask).sum())
        clean_train = train_df.loc[mask].reset_index(drop=True)

    report = {
        "raw_overlap_train_val_speakers": len(overlap_train_val),
        "raw_overlap_train_test_speakers": len(overlap_train_test),
        "raw_overlap_val_test_speakers": len(overlap_val_test),
        "dropped_train_rows_for_leakage": dropped_rows,
        "final_train_val_overlap": len(
            (set(clean_train[speaker_col].dropna()) - {"unknown"}) & val_speakers
        ),
        "final_train_test_overlap": len(
            (set(clean_train[speaker_col].dropna()) - {"unknown"}) & test_speakers
        ),
    }
    return clean_train, report


def _summarize_df(df: pd.DataFrame) -> Dict[str, Any]:
    total_sec = float(df["duration_sec"].sum()) if not df.empty else 0.0
    summary: Dict[str, Any] = {
        "num_clips": int(len(df)),
        "total_hours": round(total_sec / 3600.0, 4),
        "mean_duration_sec": round(float(df["duration_sec"].mean()), 3) if not df.empty else 0.0,
        "unique_speakers": int(df["client_id"].nunique()) if "client_id" in df.columns else 0,
    }
    if "gender" in df.columns and not df.empty:
        summary["gender_counts"] = {str(k): int(v) for k, v in df["gender"].value_counts().items()}
    if "age" in df.columns and not df.empty:
        summary["age_counts"] = {str(k): int(v) for k, v in df["age"].value_counts().items()}
    return summary


def build_and_save_all_manifests(
    config_path: str = "configs/data_config.yaml",
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Build and persist locked CV-18 manifests (Full, 1h-16h N-shot, Val, Test 1)."""
    cfg = load_yaml_config(config_path)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    manifests_dir = ensure_dir(cfg["paths"]["manifests_dir"])
    summary_path = Path(cfg["paths"]["manifests_summary"])
    resolved_cache = cache_dir or cfg["paths"].get("colab_hf_cache")

    audio_cfg = cfg["audio"]
    min_dur = float(audio_cfg["min_duration_sec"])
    max_dur = float(audio_cfg["max_duration_sec"])

    norm_cfg = ArabicNormalizerConfig.from_dict(cfg.get("text_normalization"))
    normalizer = ArabicTextNormalizer(norm_cfg)

    primary = cfg["datasets"]["primary"]
    hf_repo = primary["hf_repo"]
    text_col = primary["text_column"]
    audio_col = primary["audio_column"]
    speaker_col = primary["speaker_column"]
    dialect_label = primary["dialect_label"]
    splits_cfg = primary["splits"]

    # 1. Scan official train, validation, test splits
    raw_train_df = _scan_cv18_split(
        hf_repo, splits_cfg["train"]["hf_split"], text_col, audio_col, speaker_col,
        dialect_label, normalizer, min_dur, max_dur, cache_dir=resolved_cache,
    )
    raw_val_df = _scan_cv18_split(
        hf_repo, splits_cfg["validation"]["hf_split"], text_col, audio_col, speaker_col,
        dialect_label, normalizer, min_dur, max_dur, cache_dir=resolved_cache,
    )
    raw_test_df = _scan_cv18_split(
        hf_repo, splits_cfg["test"]["hf_split"], text_col, audio_col, speaker_col,
        dialect_label, normalizer, min_dur, max_dur, cache_dir=resolved_cache,
    )

    # 2. Enforce zero speaker leakage between train and held-out splits
    clean_train_df, leakage_report = check_speaker_disjoint(
        raw_train_df, raw_val_df, raw_test_df, speaker_col="client_id"
    )
    assert leakage_report["final_train_val_overlap"] == 0, "Speaker leakage: train vs val!"
    assert leakage_report["final_train_test_overlap"] == 0, "Speaker leakage: train vs test!"

    # 3. Deterministic shuffle & lock Full train, Val, Test 1
    shuffled_train = clean_train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    train_full_df = slice_manifest_by_hours(
        shuffled_train,
        target_hours=splits_cfg["train"].get("max_hours"),
        seed=seed,
        already_shuffled=True,
    )
    val_df = slice_manifest_by_hours(
        raw_val_df, target_hours=splits_cfg["validation"].get("max_hours"), seed=seed
    )
    test1_df = slice_manifest_by_hours(
        raw_test_df, target_hours=splits_cfg["test"].get("max_hours"), seed=seed
    )

    # Save primary manifests
    train_full_df.to_csv(manifests_dir / "cv18_train_full.csv", index=False)
    val_df.to_csv(manifests_dir / "cv18_val.csv", index=False)
    test1_df.to_csv(manifests_dir / "cv18_test.csv", index=False)

    summary: Dict[str, Any] = {
        "seed": seed,
        "primary_repo": hf_repo,
        "audio_filter": {"sampling_rate": audio_cfg["target_sampling_rate"], "min_sec": min_dur, "max_sec": max_dur},
        "speaker_leakage_check": leakage_report,
        "splits": {
            "cv18_train_full": _summarize_df(train_full_df),
            "cv18_val": _summarize_df(val_df),
            "cv18_test": _summarize_df(test1_df),
        },
    }

    # 4. Slice nested deterministic N-shot manifests from locked train_full_df
    n_shot_hours: Sequence[float] = splits_cfg["train"].get("n_shot_hours", [1.0, 2.0, 4.0, 8.0, 16.0])
    for hrs in n_shot_hours:
        label = f"{int(hrs)}h" if float(hrs).is_integer() else f"{hrs}h"
        sub_df = slice_manifest_by_hours(
            train_full_df, target_hours=float(hrs), seed=seed, already_shuffled=True
        )
        sub_df.to_csv(manifests_dir / f"cv18_train_{label}.csv", index=False)
        summary["splits"][f"cv18_train_{label}"] = _summarize_df(sub_df)

    save_json(summary, summary_path)
    return summary


def load_cv18_from_manifest(
    manifest_csv: str | Path,
    config_path: str = "configs/data_config.yaml",
    cache_dir: Optional[str] = None,
) -> Dataset:
    """Load exact locked CV-18 rows from a manifest CSV with 16 kHz Audio decoding.

    Used identically by BOTH Track A (Whisper) and Track B (ArTST).
    """
    cfg = load_yaml_config(config_path)
    primary = cfg["datasets"]["primary"]
    target_sr = int(cfg["audio"]["target_sampling_rate"])
    resolved_cache = cache_dir or cfg["paths"].get("colab_hf_cache")

    df = pd.read_csv(manifest_csv)
    if df.empty:
        raise ValueError(f"Manifest is empty: {manifest_csv}")

    hf_split = str(df["hf_split"].iloc[0])
    indices = df["hf_index"].astype(int).tolist()

    ds = load_dataset(primary["hf_repo"], split=hf_split, cache_dir=resolved_cache)
    ds = ds.select(indices)
    ds = ds.cast_column(primary["audio_column"], Audio(sampling_rate=target_sr))

    # Attach locked metadata & normalized text columns so both tracks stay 100% aligned
    ds = ds.add_column("sample_id", df["sample_id"].fillna("").astype(str).tolist())
    ds = ds.add_column("dataset", df["dataset"].fillna("").astype(str).tolist())
    ds = ds.add_column("dialect", df["dialect"].fillna("MSA").astype(str).tolist())
    ds = ds.add_column("duration_sec", df["duration_sec"].astype(float).tolist())
    ds = ds.add_column("reference_raw", df["reference_raw"].fillna("").astype(str).tolist())
    ds = ds.add_column("reference_norm", df["reference_norm"].fillna("").astype(str).tolist())
    # Ensure gender/age exist cleanly
    if "gender" in ds.column_names:
        ds = ds.remove_columns(["gender"])
    if "age" in ds.column_names:
        ds = ds.remove_columns(["age"])
    ds = ds.add_column("gender", df["gender"].fillna("unknown").astype(str).tolist())
    ds = ds.add_column("age", df["age"].fillna("unknown").astype(str).tolist())

    keep_cols = [
        "sample_id",
        "dataset",
        "dialect",
        "gender",
        "age",
        "audio",
        "duration_sec",
        "reference_raw",
        "reference_norm",
    ]
    drop_cols = [c for c in ds.column_names if c not in keep_cols]
    if drop_cols:
        ds = ds.remove_columns(drop_cols)
    return ds


def _load_fleurs_with_fallback(
    hf_repo: str,
    hf_config: str,
    hf_split: str,
    cache_dir: Optional[str] = None,
) -> Dataset:
    """Load google/fleurs cleanly across datasets 2.x/3.x and Parquet fallback."""
    try:
        return load_dataset(
            hf_repo, hf_config, split=hf_split, cache_dir=cache_dir, trust_remote_code=True
        )
    except Exception:
        # Fallback to Hugging Face auto-converted Parquet branch
        return load_dataset(
            hf_repo,
            hf_config,
            split=hf_split,
            revision="refs/convert/parquet",
            cache_dir=cache_dir,
        )


def _standardize_external_test_dataset(
    ds: Dataset,
    dataset_name: str,
    text_col: str,
    audio_col: str,
    dialect_label: str,
    normalizer: ArabicTextNormalizer,
    target_sr: int = 16000,
    max_hours: Optional[float] = None,
    seed: int = 42,
) -> Dataset:
    """Map an external HF test split into the unified evaluation dataset schema."""
    # Scan with decode=False first so duration filtering stays fast and low-RAM
    scan_ds = ds.cast_column(audio_col, Audio(decode=False))

    if max_hours is not None:
        scan_ds = scan_ds.shuffle(seed=seed)

    selected_indices: List[int] = []
    meta_rows: List[Dict[str, Any]] = []
    cum_sec = 0.0
    max_sec = float(max_hours) * 3600.0 if max_hours is not None else None

    for idx, ex in enumerate(tqdm(scan_ds, desc=f"Preparing {dataset_name} ({dialect_label})")):
        raw_text = str(ex.get(text_col, "")).strip()
        norm_text = normalizer.normalize(raw_text)
        if len(norm_text) < normalizer.config.min_chars_after_norm:
            continue

        if "duration" in ex and ex["duration"] is not None:
            dur = float(ex["duration"])
        else:
            dur = get_audio_duration_fast(ex[audio_col])

        if dur <= 0.1:
            continue
        if max_sec is not None and (cum_sec + dur) > max_sec and selected_indices:
            break

        cum_sec += dur
        selected_indices.append(idx)
        meta_rows.append(
            {
                "sample_id": f"{dataset_name}_{dialect_label}_{idx:06d}",
                "dataset": dataset_name,
                "dialect": dialect_label,
                "gender": _clean_metadata_value(ex.get("gender")),
                "age": _clean_metadata_value(ex.get("age")),
                "duration_sec": round(dur, 4),
                "reference_raw": raw_text,
                "reference_norm": norm_text,
            }
        )

    sub = scan_ds.select(selected_indices)
    # Keep only audio column from original, cast to target 16kHz Audio, then attach metadata
    drop_cols = [c for c in sub.column_names if c != audio_col]
    if drop_cols:
        sub = sub.remove_columns(drop_cols)
    if audio_col != "audio":
        sub = sub.rename_column(audio_col, "audio")
    sub = sub.cast_column("audio", Audio(sampling_rate=target_sr))

    for col in ["sample_id", "dataset", "dialect", "gender", "age", "duration_sec", "reference_raw", "reference_norm"]:
        sub = sub.add_column(col, [r[col] for r in meta_rows])

    return sub


def load_test_dataset(
    test_key: str,
    config_path: str = "configs/data_config.yaml",
    cache_dir: Optional[str] = None,
) -> Dataset:
    """Load any locked Phase 2 test set into the unified evaluation schema.

    Args:
        test_key: One of:
            - "test_1_cv18": Locked Common Voice 18 MSA test manifest
            - "test_2_fleurs": Google FLEURS ar_eg test split (Accented MSA)
            - "test_3_mgb3": MGB-3 Arabic test split (Egyptian Dialect)
            - "test_4_casablanca": UBC-NLP/Casablanca 8-country dialect test (~30 min/dialect)
    """
    cfg = load_yaml_config(config_path)
    seed = int(cfg.get("seed", 42))
    target_sr = int(cfg["audio"]["target_sampling_rate"])
    resolved_cache = cache_dir or cfg["paths"].get("colab_hf_cache")
    norm_cfg = ArabicNormalizerConfig.from_dict(cfg.get("text_normalization"))
    normalizer = ArabicTextNormalizer(norm_cfg)

    if test_key == "test_1_cv18":
        manifest_path = Path(cfg["paths"]["manifests_dir"]) / "cv18_test.csv"
        return load_cv18_from_manifest(manifest_path, config_path=config_path, cache_dir=resolved_cache)

    if test_key == "test_2_fleurs":
        tcfg = cfg["datasets"]["test_2_fleurs"]
        ds = _load_fleurs_with_fallback(
            tcfg["hf_repo"], tcfg["hf_config"], tcfg["hf_split"], cache_dir=resolved_cache
        )
        return _standardize_external_test_dataset(
            ds,
            dataset_name=tcfg["name"],
            text_col=tcfg["text_column"],
            audio_col=tcfg["audio_column"],
            dialect_label=tcfg["dialect_label"],
            normalizer=normalizer,
            target_sr=target_sr,
            max_hours=tcfg.get("max_hours"),
            seed=seed,
        )

    if test_key == "test_3_mgb3":
        tcfg = cfg["datasets"]["test_3_mgb3"]
        ds = load_dataset(tcfg["hf_repo"], split=tcfg["hf_split"], cache_dir=resolved_cache)
        return _standardize_external_test_dataset(
            ds,
            dataset_name=tcfg["name"],
            text_col=tcfg["text_column"],
            audio_col=tcfg["audio_column"],
            dialect_label=tcfg["dialect_label"],
            normalizer=normalizer,
            target_sr=target_sr,
            max_hours=tcfg.get("max_hours"),
            seed=seed,
        )

    if test_key == "test_4_casablanca":
        tcfg = cfg["datasets"]["test_4_casablanca"]
        parts: List[Dataset] = []
        for country in tcfg["configs"]:
            raw_ds = load_dataset(
                tcfg["hf_repo"], country, split=tcfg["hf_split"], cache_dir=resolved_cache
            )
            part = _standardize_external_test_dataset(
                raw_ds,
                dataset_name=tcfg["name"],
                text_col=tcfg["text_column"],
                audio_col=tcfg["audio_column"],
                dialect_label=country,
                normalizer=normalizer,
                target_sr=target_sr,
                max_hours=tcfg.get("max_hours_per_dialect", 0.5),
                seed=seed,
            )
            parts.append(part)
        return concatenate_datasets(parts)

    raise ValueError(
        f"Unknown test_key '{test_key}'. Choose from: "
        "test_1_cv18, test_2_fleurs, test_3_mgb3, test_4_casablanca."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & lock Phase 2 Arabic ASR manifests.")
    parser.add_argument("--config", type=str, default="configs/data_config.yaml")
    parser.add_argument("--cache-dir", type=str, default=None)
    args = parser.parse_args()

    summary = build_and_save_all_manifests(config_path=args.config, cache_dir=args.cache_dir)
    print("\n=== Locked Phase 2 Manifests Summary ===")
    print(f"Speaker leakage check: {summary['speaker_leakage_check']}")
    for split_name, stats in summary["splits"].items():
        print(
            f"  - {split_name:18s}: {stats['num_clips']:6d} clips | "
            f"{stats['total_hours']:6.2f} hrs | {stats['unique_speakers']:4d} speakers"
        )


if __name__ == "__main__":
    main()

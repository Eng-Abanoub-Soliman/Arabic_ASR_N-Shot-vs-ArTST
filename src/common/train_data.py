"""Additive training & validation data helpers shared by Track A (Whisper) and Track B (ArTST).

Implements docs/PHASE2_PLAN.md (§3.2):
- build_val_mini_manifest: deterministic 1,000-clip subset of cv18_val sorted by hf_index
- load_train_dataset: wraps load_cv18_from_manifest and adds integer `input_length` column
- load_val_dataset: loads cv18_val_mini or cv18_val without augmentation
- WorkerSeededAugmentor: single-init per DataLoader worker RNG-isolated waveform augmentor
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from datasets import Dataset

from src.common.audio_utils import AudioAugmentor, AudioAugmentorConfig
from src.common.dataset_builder import load_cv18_from_manifest
from src.common.io_utils import ensure_dir, load_yaml_config

PathLike = str | Path


def build_val_mini_manifest(
    val_csv: PathLike = "results/manifests/cv18_val.csv",
    out_csv: PathLike | None = "results/manifests/cv18_val_mini.csv",
    n_clips: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a deterministic subset of ``cv18_val`` sorted by ``hf_index``.

    Args:
        val_csv: Path to the locked full validation manifest.
        out_csv: Destination CSV path (if None, returns DataFrame without writing).
        n_clips: Number of clips to sample (default 1000).
        seed: Random seed (default 42).

    Returns:
        DataFrame with ``n_clips`` rows, strictly a subset of ``val_csv``.
    """
    val_df = pd.read_csv(val_csv)
    if n_clips <= 0 or n_clips > len(val_df):
        raise ValueError(f"n_clips must be in [1, {len(val_df)}], got {n_clips}")

    mini_df = (
        val_df.sample(n=n_clips, random_state=seed)
        .sort_values("hf_index")
        .reset_index(drop=True)
    )

    if "sample_id" in val_df.columns:
        assert set(mini_df["sample_id"]).issubset(set(val_df["sample_id"])), (
            "val_mini must be a strict subset of cv18_val"
        )
    assert len(mini_df) == n_clips

    if out_csv is not None:
        out_path = Path(out_csv)
        ensure_dir(out_path.parent)
        mini_df.to_csv(out_path, index=False)

    return mini_df


def load_train_dataset(
    manifest_csv: PathLike,
    data_config_path: PathLike = "configs/data_config.yaml",
    cache_dir: str | None = None,
) -> Dataset:
    """Load a locked CV-18 training manifest and attach integer ``input_length`` column.

    ``input_length = (np.asarray(ds["duration_sec"]) * target_sr).astype(np.int64)``
    is added via ``Dataset.add_column`` BEFORE callers attach ``.with_transform()``.
    Used by ArTST ``group_by_length=True`` (``length_column_name="input_length"``)
    and logged for Whisper.
    """
    cfg = load_yaml_config(data_config_path)
    target_sr = int(cfg["audio"]["target_sampling_rate"])

    ds = load_cv18_from_manifest(
        manifest_csv=manifest_csv,
        config_path=str(data_config_path),
        cache_dir=cache_dir,
    )

    durations = np.asarray(ds["duration_sec"], dtype=np.float64)
    input_lengths = (durations * target_sr).astype(np.int64).tolist()
    if "input_length" in ds.column_names:
        ds = ds.remove_columns(["input_length"])
    ds = ds.add_column("input_length", input_lengths)
    return ds


def load_val_dataset(
    subset: Literal["mini", "full"] = "mini",
    data_config_path: PathLike = "configs/data_config.yaml",
    cache_dir: str | None = None,
) -> Dataset:
    """Load the locked validation dataset (``mini`` = 1,000 clips or ``full`` = 2,442 clips).

    Never attaches waveform augmentation.
    """
    if subset not in ("mini", "full"):
        raise ValueError(f"subset must be 'mini' or 'full', got {subset!r}")

    cfg = load_yaml_config(data_config_path)
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    manifest_name = "cv18_val_mini.csv" if subset == "mini" else "cv18_val.csv"
    manifest_path = manifests_dir / manifest_name

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Validation manifest not found: {manifest_path}. "
            "Run build_val_mini_manifest() first if loading subset='mini'."
        )

    return load_cv18_from_manifest(
        manifest_csv=manifest_path,
        config_path=str(data_config_path),
        cache_dir=cache_dir,
    )


def _current_worker_id() -> int:
    try:
        import torch.utils.data

        info = torch.utils.data.get_worker_info()
        return int(info.id) if info is not None else 0
    except ImportError:
        return 0


class WorkerSeededAugmentor:
    """Lazy, single-init per-worker waveform augmentor for PyTorch DataLoader workers.

    On a worker's first call, constructs ``AudioAugmentor`` once with:
        ``seed = base_seed + 1000 * worker_id``
    where ``worker_id`` comes from ``torch.utils.data.get_worker_info()`` (0 when
    ``num_workers == 0``). The RNG stream is never re-seeded per call or per epoch,
    so persistent workers draw fresh perturbations every epoch while remaining
    reproducible and avoiding forked-worker duplicate RNG streams.

    MUST ONLY be attached to training datasets — never validation or test splits.
    """

    def __init__(
        self,
        config: AudioAugmentorConfig | Mapping[str, Any] | None = None,
        sample_rate: int = 16000,
        base_seed: int = 42,
        *,
        data_config_path: PathLike | None = None,
    ) -> None:
        if config is None and data_config_path is not None:
            cfg = load_yaml_config(data_config_path)
            config = AudioAugmentorConfig.from_dict(cfg.get("augmentation"))
            sample_rate = int(cfg.get("audio", {}).get("target_sampling_rate", sample_rate))
        elif isinstance(config, Mapping):
            config = AudioAugmentorConfig.from_dict(config)
        elif config is None:
            config = AudioAugmentorConfig()

        self.config: AudioAugmentorConfig = config
        self.sample_rate: int = int(sample_rate)
        self.base_seed: int = int(base_seed)

        self._augmentor: AudioAugmentor | None = None
        self._worker_id: int | None = None
        self._pid: int | None = None
        self._init_count: int = 0

    def __getstate__(self) -> dict[str, Any]:
        # Reset live RNG/augmentor state across worker spawn/pickling so each worker
        # initializes its own worker-seeded stream lazily on first call.
        return {
            "config": self.config,
            "sample_rate": self.sample_rate,
            "base_seed": self.base_seed,
            "_augmentor": None,
            "_worker_id": None,
            "_pid": None,
            "_init_count": 0,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _ensure_augmentor(self) -> AudioAugmentor:
        pid = os.getpid()
        if self._augmentor is None or self._pid != pid:
            worker_id = _current_worker_id()
            seed = self.base_seed + 1000 * worker_id
            self._augmentor = AudioAugmentor(
                config=self.config,
                sample_rate=self.sample_rate,
                seed=seed,
            )
            self._worker_id = worker_id
            self._pid = pid
            self._init_count += 1
        return self._augmentor

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        return self._ensure_augmentor()(waveform)

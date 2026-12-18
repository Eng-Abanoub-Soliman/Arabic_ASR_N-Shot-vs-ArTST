"""Shared configuration, seeding, and standardized JSON/JSONL I/O utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import numpy as np
import yaml

PathLike = Union[str, Path]


def ensure_dir(path: PathLike) -> Path:
    """Create directory (and parents) if it does not exist and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml_config(path: PathLike) -> Dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj: Any, path: PathLike, indent: int = 2) -> Path:
    """Save an object as UTF-8 JSON (preserving Arabic characters)."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    return out_path


def load_json(path: PathLike) -> Any:
    """Load a UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(records: Iterable[Dict[str, Any]], path: PathLike) -> Path:
    """Write an iterable of dictionaries to UTF-8 JSONL."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def load_jsonl(path: PathLike) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dictionaries."""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def make_prediction_record(
    *,
    sample_id: str,
    dataset: str,
    dialect: str,
    reference_raw: str,
    prediction_raw: str,
    reference_norm: str,
    prediction_norm: str,
    decoding_mode: str,
    inference_time_sec: float,
    model_name: str,
    duration_sec: float = 0.0,
    gender: Optional[str] = None,
    age: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a standardized prediction record matching docs/REPO_STRUCTURE.md."""
    return {
        "sample_id": str(sample_id),
        "dataset": str(dataset),
        "dialect": str(dialect),
        "gender": str(gender) if gender else "unknown",
        "age": str(age) if age else "unknown",
        "duration_sec": round(float(duration_sec), 4),
        "reference_raw": str(reference_raw),
        "prediction_raw": str(prediction_raw),
        "reference_norm": str(reference_norm),
        "prediction_norm": str(prediction_norm),
        "decoding_mode": str(decoding_mode),
        "inference_time_sec": round(float(inference_time_sec), 6),
        "model_name": str(model_name),
    }

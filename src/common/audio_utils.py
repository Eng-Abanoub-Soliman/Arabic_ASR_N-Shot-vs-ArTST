"""Shared audio loading, 16 kHz resampling, normalization, and training augmentation."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import librosa
import numpy as np
import soundfile as sf

AudioInput = Union[str, Path, Mapping[str, Any], Tuple[np.ndarray, int]]


def _to_mono_float32(waveform: np.ndarray) -> np.ndarray:
    """Convert any 1D/2D audio array to contiguous 1D float32 mono."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        # Handle both (samples, channels) and (channels, samples)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def peak_normalize(waveform: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Scale waveform amplitude to [-1.0, 1.0] safely."""
    arr = np.asarray(waveform, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak < eps:
        return arr
    return (arr / peak).astype(np.float32)


def load_and_resample(
    audio_input: AudioInput,
    target_sr: int = 16000,
    mono: bool = True,
    apply_peak_norm: bool = False,
) -> Tuple[np.ndarray, int]:
    """Load audio from a path, HF Audio dict, or (array, sr) tuple and resample to 16 kHz.

    Args:
        audio_input: File path, Hugging Face Audio dict ({"array", "sampling_rate"} or {"bytes"}),
            or (waveform, sampling_rate) tuple.
        target_sr: Target sampling rate in Hz (default 16000).
        mono: Convert multi-channel audio to mono.
        apply_peak_norm: Peak-normalize waveform to [-1, 1].

    Returns:
        Tuple of (float32 1D waveform numpy array, target_sr).
    """
    if isinstance(audio_input, (str, Path)):
        try:
            waveform, sr = sf.read(str(audio_input), dtype="float32")
        except Exception:
            waveform, sr = librosa.load(str(audio_input), sr=None, mono=mono)
    elif isinstance(audio_input, Mapping):
        if "array" in audio_input and audio_input["array"] is not None:
            waveform = np.asarray(audio_input["array"], dtype=np.float32)
            sr = int(audio_input["sampling_rate"])
        elif "bytes" in audio_input and audio_input["bytes"] is not None:
            try:
                waveform, sr = sf.read(io.BytesIO(audio_input["bytes"]), dtype="float32")
            except Exception:
                waveform, sr = librosa.load(io.BytesIO(audio_input["bytes"]), sr=None, mono=mono)
        elif "path" in audio_input and audio_input["path"]:
            return load_and_resample(
                audio_input["path"],
                target_sr=target_sr,
                mono=mono,
                apply_peak_norm=apply_peak_norm,
            )
        else:
            raise ValueError("Unsupported audio dict format; expected 'array', 'bytes', or 'path'.")
    elif isinstance(audio_input, tuple) and len(audio_input) == 2:
        waveform, sr = audio_input
        sr = int(sr)
    else:
        raise TypeError(f"Unsupported audio_input type: {type(audio_input)}")

    if mono:
        waveform = _to_mono_float32(waveform)
    else:
        waveform = np.asarray(waveform, dtype=np.float32)

    if sr != target_sr and waveform.size > 0:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr

    if apply_peak_norm:
        waveform = peak_normalize(waveform)

    return waveform, sr


def get_audio_duration_fast(audio_entry: Mapping[str, Any]) -> float:
    """Compute clip duration in seconds quickly without full decoding when possible."""
    # Case 1: Already decoded HF Audio dict
    if "array" in audio_entry and audio_entry["array"] is not None:
        sr = int(audio_entry["sampling_rate"])
        return float(len(audio_entry["array"])) / float(sr) if sr > 0 else 0.0

    # Case 2: Raw bytes from Audio(decode=False)
    raw_bytes = audio_entry.get("bytes")
    if raw_bytes:
        try:
            info = sf.info(io.BytesIO(raw_bytes))
            return float(info.frames) / float(info.samplerate)
        except Exception:
            try:
                y, sr = librosa.load(io.BytesIO(raw_bytes), sr=None, mono=True)
                return float(len(y)) / float(sr)
            except Exception:
                return 0.0

    # Case 3: File path on disk
    path = audio_entry.get("path")
    if path and Path(path).exists():
        try:
            info = sf.info(str(path))
            return float(info.frames) / float(info.samplerate)
        except Exception:
            try:
                return float(librosa.get_duration(path=str(path)))
            except Exception:
                return 0.0

    return 0.0


def compute_duration_sec(waveform: np.ndarray, sr: int = 16000) -> float:
    """Return waveform duration in seconds."""
    if sr <= 0:
        return 0.0
    return float(len(waveform)) / float(sr)


def is_valid_duration(duration_sec: float, min_sec: float = 1.0, max_sec: float = 15.0) -> bool:
    """Check whether clip duration lies within [min_sec, max_sec]."""
    return float(min_sec) <= float(duration_sec) <= float(max_sec)


@dataclass
class AudioAugmentorConfig:
    """Training-only waveform augmentation settings."""

    enabled_for_train: bool = True
    apply_prob: float = 0.5
    speed_perturb_prob: float = 0.3
    speed_factors: Tuple[float, ...] = (0.9, 1.0, 1.1)
    noise_prob: float = 0.3
    snr_db_range: Tuple[float, float] = (15.0, 30.0)
    gain_prob: float = 0.3
    gain_db_range: Tuple[float, float] = (-6.0, 6.0)

    @classmethod
    def from_dict(cls, cfg: Optional[Mapping[str, Any]] = None) -> "AudioAugmentorConfig":
        if not cfg:
            return cls()
        kwargs: dict[str, Any] = {}
        for field_name in cls.__dataclass_fields__:
            if field_name in cfg:
                val = cfg[field_name]
                if field_name in {"speed_factors", "snr_db_range", "gain_db_range"}:
                    val = tuple(val)
                kwargs[field_name] = val
        return cls(**kwargs)


class AudioAugmentor:
    """Lightweight waveform augmentor (speed perturbation, Gaussian noise, random gain).

    MUST ONLY be applied to training audio, never validation or test splits.
    """

    def __init__(
        self,
        config: Optional[AudioAugmentorConfig] = None,
        sample_rate: int = 16000,
        seed: int = 42,
    ) -> None:
        self.config = config or AudioAugmentorConfig()
        self.sample_rate = sample_rate
        self.rng = np.random.default_rng(seed)

    def _speed_perturb(self, waveform: np.ndarray, factor: float) -> np.ndarray:
        if abs(factor - 1.0) < 1e-3 or waveform.size < 160:
            return waveform
        # Resample-based speed perturbation changes tempo slightly without heavy phase vocoder cost
        fake_sr = int(round(self.sample_rate * factor))
        return librosa.resample(waveform, orig_sr=fake_sr, target_sr=self.sample_rate).astype(
            np.float32
        )

    def _add_gaussian_noise(self, waveform: np.ndarray, snr_db: float) -> np.ndarray:
        signal_power = float(np.mean(waveform**2))
        if signal_power <= 1e-10:
            return waveform
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = self.rng.normal(0.0, np.sqrt(noise_power), size=waveform.shape).astype(np.float32)
        return np.clip(waveform + noise, -1.0, 1.0).astype(np.float32)

    def _apply_gain(self, waveform: np.ndarray, gain_db: float) -> np.ndarray:
        scale = float(10.0 ** (gain_db / 20.0))
        return np.clip(waveform * scale, -1.0, 1.0).astype(np.float32)

    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        """Apply random waveform augmentations with configured probabilities."""
        arr = np.asarray(waveform, dtype=np.float32)
        if not self.config.enabled_for_train or arr.size == 0:
            return arr
        if self.rng.random() > self.config.apply_prob:
            return arr

        out = arr.copy()

        # 1. Speed perturbation
        if self.rng.random() < self.config.speed_perturb_prob:
            factors: Sequence[float] = self.config.speed_factors
            factor = float(factors[int(self.rng.integers(0, len(factors)))])
            out = self._speed_perturb(out, factor)

        # 2. Random gain scaling
        if self.rng.random() < self.config.gain_prob:
            low, high = self.config.gain_db_range
            gain_db = float(self.rng.uniform(low, high))
            out = self._apply_gain(out, gain_db)

        # 3. Additive Gaussian background noise
        if self.rng.random() < self.config.noise_prob:
            low, high = self.config.snr_db_range
            snr_db = float(self.rng.uniform(low, high))
            out = self._add_gaussian_noise(out, snr_db)

        return out

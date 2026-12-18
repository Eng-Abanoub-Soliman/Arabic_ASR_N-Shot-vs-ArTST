"""Track A — Paper 1: N-Shot Benchmarking of Whisper (Abanoub & Yousef)."""

from src.whisper_track.infer_whisper import (
    WhisperTranscriber,
    load_transcriber,
    set_default_transcriber,
    transcribe_audio,
    truncate_repetition_loop,
)
from src.whisper_track.model_whisper import (
    WhisperDataCollator,
    apply_whisper_model_settings,
    configure_generation,
    detect_hardware_profile,
    freeze_whisper_conv_stem,
    load_model,
    load_processor,
    load_whisper_config,
    make_whisper_transform,
)
from src.whisper_track.train_whisper import (
    TrainSummaryCallback,
    build_training_args,
    cleanup_checkpoints,
    make_trainer,
    train_one_run,
)

__all__ = [
    "TrainSummaryCallback",
    "WhisperDataCollator",
    "WhisperTranscriber",
    "apply_whisper_model_settings",
    "build_training_args",
    "cleanup_checkpoints",
    "configure_generation",
    "detect_hardware_profile",
    "freeze_whisper_conv_stem",
    "load_model",
    "load_processor",
    "load_transcriber",
    "load_whisper_config",
    "make_trainer",
    "make_whisper_transform",
    "set_default_transcriber",
    "train_one_run",
    "transcribe_audio",
    "truncate_repetition_loop",
]

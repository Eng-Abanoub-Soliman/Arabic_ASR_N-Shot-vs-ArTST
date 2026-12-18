"""Track B — Paper 2: ArTST Arabic Text and Speech Transformer (Begad & Adham)."""

from src.artst_track.infer_artst import (
    ArTSTTranscriber,
    load_transcriber,
    set_default_transcriber,
    transcribe_audio,
)
from src.artst_track.model_artst import (
    SpeechT5ASRCollator,
    apply_artst_model_settings,
    detect_hardware_profile,
    load_artst_config,
    load_model,
    load_tokenizer_and_processor,
    make_artst_transform,
    tokenizer_coverage_report,
)
from src.artst_track.train_artst import (
    TrainSummaryCallback,
    build_training_args,
    cleanup_checkpoints,
    make_trainer,
    save_artst_final_best,
    train_one_run,
)

__all__ = [
    "ArTSTTranscriber",
    "SpeechT5ASRCollator",
    "TrainSummaryCallback",
    "apply_artst_model_settings",
    "build_training_args",
    "cleanup_checkpoints",
    "detect_hardware_profile",
    "load_artst_config",
    "load_model",
    "load_tokenizer_and_processor",
    "load_transcriber",
    "make_artst_transform",
    "make_trainer",
    "save_artst_final_best",
    "set_default_transcriber",
    "tokenizer_coverage_report",
    "train_one_run",
    "transcribe_audio",
]

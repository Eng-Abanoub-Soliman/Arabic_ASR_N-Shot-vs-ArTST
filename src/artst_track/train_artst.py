"""Track B (Paper 2: ArTST / SpeechT5ForSpeechToText) fine-tuning pipeline and CLI.

Implements docs/PHASE2_PLAN.md (§5.2, §7.1, §7.2):
- Independent fresh start per run (set_global_seed + base MBZUAI/artst_asr)
- Hardware-profiled effective batch size = 32 (A100/L4), bf16 with optional fp32+TF32 fallback
- Dynamic raw-waveform batching via group_by_length=True & length_column_name="input_length"
- processing_class=processor (Transformers >= 4.46)
- Train-only WorkerSeededAugmentor; val_mini in-loop early stopping; full cv18_val + 300-clip
  unaugmented train probe scored once on the best checkpoint (direct metric indexing)
- Smoke runs strictly isolated under checkpoints/_smoke/<run_name> and results/artst/_smoke/<run_name>
- Self-contained final_best/ (model + processor + tokenizer incl. spm_char.model + trainer_state.json)
- Checkpoints retained (save_total_limit=2); cleanup_checkpoints is opt-in (--cleanup)
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import datasets
import jiwer
import pandas as pd
import torch
import transformers
from transformers import (
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

from src.artst_track.model_artst import (
    SpeechT5ASRCollator,
    load_artst_config,
    load_model,
    load_tokenizer_and_processor,
    make_artst_transform,
)
from src.common.io_utils import ensure_dir, save_json, set_global_seed
from src.common.train_data import WorkerSeededAugmentor, load_train_dataset, load_val_dataset
from src.evaluation.metrics import build_hf_compute_metrics

PathLike = str | Path

ALLOWED_TRAINING_DATASETS: frozenset[str] = frozenset({"cv18_train", "cv18_validation"})


def _assert_allowed_dataset_split(ds: Any, expected_split: str) -> None:
    """Runtime guard ensuring only locked train/validation datasets enter the Trainer."""
    if "dataset" not in ds.column_names:
        raise ValueError(f"Dataset for {expected_split!r} is missing required 'dataset' column.")
    present = set(ds["dataset"])
    if not present.issubset(ALLOWED_TRAINING_DATASETS):
        raise ValueError(
            f"Disallowed dataset split(s) {present - ALLOWED_TRAINING_DATASETS} passed to Trainer."
        )
    if present != {expected_split}:
        raise ValueError(
            f"Expected dataset split {expected_split!r}, found {sorted(present)}."
        )


def _resolve_run_dirs(
    drive_root: PathLike,
    results_root: PathLike,
    run_name: str,
    smoke: bool,
) -> tuple[Path, Path]:
    """Keep smoke artifacts strictly isolated under ``_smoke/`` (never production dirs)."""
    if smoke:
        output_dir = Path(drive_root) / "checkpoints" / "_smoke" / run_name
        results_dir = Path(results_root) / "artst" / "_smoke" / run_name
    else:
        output_dir = Path(drive_root) / "checkpoints" / run_name
        results_dir = Path(results_root) / "artst" / run_name
    return output_dir, results_dir


def _tensorboard_available() -> bool:
    return (
        importlib.util.find_spec("tensorboard") is not None
        or importlib.util.find_spec("tensorboardX") is not None
    )


def _resolve_bf16_flag(requested_bf16: bool) -> bool:
    if not requested_bf16:
        return False
    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


class TrainSummaryCallback(TrainerCallback):
    """Persist Trainer log history to CSV on every log/eval event and at train end."""

    def __init__(self, csv_paths: Sequence[PathLike]) -> None:
        self.csv_paths = [Path(p) for p in csv_paths]

    def _flush(self, state: TrainerState) -> None:
        if not state.log_history:
            return
        df = pd.DataFrame(state.log_history)
        for path in self.csv_paths:
            ensure_dir(path.parent)
            df.to_csv(path, index=False)

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._flush(state)

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._flush(state)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._flush(state)


def build_training_args(
    cfg: dict[str, Any],
    run_name: str,
    output_dir: PathLike,
    smoke: bool = False,
    max_steps: int | None = None,
) -> Seq2SeqTrainingArguments:
    """Construct ``Seq2SeqTrainingArguments`` strictly from ``artst_config.yaml`` (§5.2)."""
    tcfg = cfg["training"]
    seed = int(tcfg.get("seed", 42))
    out_dir = str(output_dir)

    use_bf16 = _resolve_bf16_flag(bool(tcfg.get("bf16", True)))
    use_tf32 = bool(tcfg.get("tf32", False)) and torch.cuda.is_available()

    requested_optim = str(tcfg.get("optim", "adamw_torch_fused"))
    optim = (
        requested_optim
        if (torch.cuda.is_available() or requested_optim != "adamw_torch_fused")
        else "adamw_torch"
    )

    num_workers = int(tcfg.get("dataloader_num_workers", 4))
    if smoke:
        num_workers = 0
    persistent_workers = (
        bool(tcfg.get("dataloader_persistent_workers", True)) if num_workers > 0 else False
    )
    prefetch_factor = int(tcfg.get("dataloader_prefetch_factor", 4)) if num_workers > 0 else None

    eval_steps = 10 if smoke else int(tcfg.get("eval_steps", 300))
    save_steps = 10 if smoke else int(tcfg.get("save_steps", 300))
    logging_steps = 5 if smoke else int(tcfg.get("logging_steps", 25))
    resolved_max_steps = int(max_steps) if max_steps is not None else (20 if smoke else -1)
    num_epochs = 1.0 if smoke else float(tcfg.get("num_train_epochs", 6))

    report_to = ["tensorboard"] if _tensorboard_available() else []

    kwargs: dict[str, Any] = {
        "output_dir": out_dir,
        "run_name": run_name,
        "do_train": True,
        "do_eval": True,
        "predict_with_generate": True,
        "generation_max_length": int(tcfg.get("generation_max_length", 200)),
        "generation_num_beams": 1,
        "per_device_train_batch_size": int(tcfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(tcfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(tcfg["gradient_accumulation_steps"]),
        "learning_rate": float(tcfg["learning_rate"]),
        "weight_decay": float(tcfg.get("weight_decay", 0.01)),
        "max_grad_norm": float(tcfg.get("max_grad_norm", 1.0)),
        "lr_scheduler_type": str(tcfg.get("lr_scheduler_type", "linear")),
        "num_train_epochs": num_epochs,
        "max_steps": resolved_max_steps,
        "eval_strategy": "steps",
        "eval_steps": eval_steps,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "logging_steps": logging_steps,
        "save_total_limit": int(tcfg.get("save_total_limit", 2)),
        "load_best_model_at_end": True,
        "metric_for_best_model": str(tcfg.get("metric_for_best_model", "wer")),
        "greater_is_better": bool(tcfg.get("greater_is_better", False)),
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "bf16": use_bf16,
        "fp16": False,
        "gradient_checkpointing": bool(tcfg.get("gradient_checkpointing", False)),
        "optim": optim,
        "report_to": report_to,
        "dataloader_num_workers": num_workers,
        "dataloader_persistent_workers": persistent_workers,
        "seed": seed,
        "data_seed": seed,
    }
    if prefetch_factor is not None:
        kwargs["dataloader_prefetch_factor"] = prefetch_factor

    # Support both transformers 4.46+ (Colab target) and 5.x (local) cleanly
    valid_params = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters)
    if "group_by_length" in valid_params:
        kwargs["group_by_length"] = bool(tcfg.get("group_by_length", True))
    if "length_column_name" in valid_params:
        kwargs["length_column_name"] = str(tcfg.get("length_column_name", "input_length"))
    if "tf32" in valid_params and use_tf32:
        kwargs["tf32"] = True

    warmup_ratio = float(tcfg.get("warmup_ratio", 0.1))
    if "warmup_ratio" in valid_params:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in valid_params:
        kwargs["warmup_steps"] = warmup_ratio

    return Seq2SeqTrainingArguments(**kwargs)


def make_trainer(
    cfg: dict[str, Any],
    run_name: str,
    drive_root: PathLike = "/content/drive/MyDrive/Arabic_ASR_Phase2",
    smoke: bool = False,
    *,
    data_config_path: PathLike = "configs/data_config.yaml",
    results_root: PathLike = "results",
    cache_dir: str | None = None,
    max_steps: int | None = None,
    model: Any | None = None,
    processor: Any | None = None,
    tokenizer: Any | None = None,
    train_dataset: Any | None = None,
    eval_dataset: Any | None = None,
) -> Seq2SeqTrainer:
    """Assemble ``Seq2SeqTrainer`` for an ArTST fine-tuning run (§5.2)."""
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    run_cfg = cfg.get("run", {})
    seed = int(tcfg.get("seed", 42))

    output_dir, results_dir = _resolve_run_dirs(drive_root, results_root, run_name, smoke)
    ensure_dir(output_dir)
    ensure_dir(results_dir)

    if processor is None or tokenizer is None:
        loaded_tok, loaded_proc = load_tokenizer_and_processor(
            mcfg["pretrained_id"],
            cache_dir=cache_dir,
        )
        tokenizer = tokenizer or loaded_tok
        processor = processor or loaded_proc

    if model is None:
        model = load_model(
            mcfg["pretrained_id"],
            freeze_feature_encoder=bool(mcfg.get("freeze_feature_encoder", True)),
            cache_dir=cache_dir,
        )

    if train_dataset is None:
        manifest_csv = run_cfg.get("manifest")
        if not manifest_csv:
            raise ValueError(f"Run {run_name!r} has no training manifest (train=false?).")
        train_dataset = load_train_dataset(
            manifest_csv,
            data_config_path=data_config_path,
            cache_dir=cache_dir,
        )
    if eval_dataset is None:
        eval_subset = "mini" if str(tcfg.get("eval_subset", "val_mini")) == "val_mini" else "full"
        eval_dataset = load_val_dataset(
            subset=eval_subset,
            data_config_path=data_config_path,
            cache_dir=cache_dir,
        )

    _assert_allowed_dataset_split(train_dataset, "cv18_train")
    _assert_allowed_dataset_split(eval_dataset, "cv18_validation")

    if "input_length" not in train_dataset.column_names:
        raise ValueError(
            "ArTST train_dataset is missing integer column 'input_length' "
            "(load via src.common.train_data.load_train_dataset)."
        )

    if smoke:
        train_dataset = train_dataset.select(range(min(64, len(train_dataset))))
        eval_dataset = eval_dataset.select(range(min(64, len(eval_dataset))))

    use_aug = bool(tcfg.get("augmentation", True))
    train_augmentor = (
        WorkerSeededAugmentor(data_config_path=data_config_path, base_seed=seed)
        if use_aug
        else None
    )

    # CRITICAL: augmentor ONLY on train; eval NEVER receives an augmentor
    train_ds_transformed = train_dataset.with_transform(
        make_artst_transform(processor, augmentor=train_augmentor)
    )
    eval_ds_transformed = eval_dataset.with_transform(
        make_artst_transform(processor, augmentor=None)
    )

    collator = SpeechT5ASRCollator(processor=processor)
    training_args = build_training_args(
        cfg,
        run_name=run_name,
        output_dir=output_dir,
        smoke=smoke,
        max_steps=max_steps,
    )

    callbacks: list[TrainerCallback] = [
        EarlyStoppingCallback(
            early_stopping_patience=int(tcfg.get("early_stopping_patience", 3)),
            early_stopping_threshold=float(tcfg.get("early_stopping_threshold", 0.1)),
        ),
        TrainSummaryCallback(
            csv_paths=[
                results_dir / "log_history.csv",
                output_dir / "log_history.csv",
            ]
        ),
    ]

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds_transformed,
        eval_dataset=eval_ds_transformed,
        data_collator=collator,
        processing_class=processor,
        compute_metrics=build_hf_compute_metrics(
            tokenizer,
            data_config_path=data_config_path,
        ),
        callbacks=callbacks,
    )
    trainer._artst_processor = processor  # type: ignore[attr-defined]
    trainer._artst_tokenizer = tokenizer  # type: ignore[attr-defined]
    trainer._raw_train_dataset = train_dataset  # type: ignore[attr-defined]
    return trainer


def save_artst_final_best(
    trainer: Seq2SeqTrainer,
    processor: Any,
    tokenizer: Any,
    output_dir: PathLike,
) -> Path:
    """Save self-contained ArTST ``final_best/`` (weights, processor, tokenizer+spm_char.model, state)."""
    out_root = Path(output_dir)
    final_best_dir = ensure_dir(out_root / "final_best")

    trainer.save_model(str(final_best_dir))
    if getattr(trainer.model, "generation_config", None) is not None:
        trainer.model.generation_config.save_pretrained(str(final_best_dir))

    processor.save_pretrained(str(final_best_dir))
    tokenizer.save_pretrained(str(final_best_dir))

    # Guarantee spm_char.model is present in final_best/ for fresh-process reload (G3 / W4)
    spm_target = final_best_dir / "spm_char.model"
    if not spm_target.exists():
        vocab_file = getattr(tokenizer, "vocab_file", None)
        if vocab_file and Path(vocab_file).exists():
            shutil.copy2(vocab_file, spm_target)

    root_state_path = out_root / "trainer_state.json"
    trainer.state.save_to_json(str(root_state_path))
    shutil.copy2(root_state_path, final_best_dir / "trainer_state.json")

    return final_best_dir


def cleanup_checkpoints(
    output_dir: PathLike,
    keep: Sequence[str] = ("final_best",),
) -> None:
    """Opt-in checkpoint cleanup (--cleanup only; default OFF per D9)."""
    root = Path(output_dir)
    if not root.exists():
        return
    keep_set = set(keep)
    for child in root.iterdir():
        if child.name in keep_set:
            continue
        if child.is_dir() and child.name.startswith("checkpoint-"):
            shutil.rmtree(child)


def _extract_best_step(state: TrainerState) -> int | None:
    if state.best_model_checkpoint:
        name = Path(state.best_model_checkpoint).name
        if name.startswith("checkpoint-"):
            try:
                return int(name.split("-")[-1])
            except ValueError:
                pass
    best_wer = None
    best_step = None
    for entry in state.log_history:
        if "eval_wer" in entry and "step" in entry:
            val = float(entry["eval_wer"])
            if best_wer is None or val < best_wer:
                best_wer = val
                best_step = int(entry["step"])
    return best_step


def train_one_run(
    run_name: str,
    *,
    config_path: PathLike = "configs/artst_config.yaml",
    data_config_path: PathLike = "configs/data_config.yaml",
    drive_root: PathLike = "/content/drive/MyDrive/Arabic_ASR_Phase2",
    results_root: PathLike = "results",
    cache_dir: str | None = None,
    hardware: str | None = None,
    resume: bool = True,
    smoke: bool = False,
    max_steps: int | None = None,
    fp32_tf32: bool = False,
    cleanup: bool = False,
) -> dict[str, Any]:
    """Execute one independent ArTST fine-tuning run end-to-end (§5.2)."""
    cfg = load_artst_config(config_path, run_name=run_name, hardware=hardware)
    run_cfg = cfg["run"]
    if run_cfg.get("train", True) is False:
        raise ValueError(f"Run {run_name!r} is marked train=false (evaluation-only baseline).")

    if fp32_tf32:
        cfg["training"]["bf16"] = False
        cfg["training"]["tf32"] = True

    # Step 0: Fresh start per run — seed first, then load fresh base MBZUAI/artst_asr
    seed = int(cfg["training"].get("seed", 42))
    set_global_seed(seed)

    output_dir, results_dir = _resolve_run_dirs(drive_root, results_root, run_name, smoke)
    ensure_dir(output_dir)
    ensure_dir(results_dir)

    trainer = make_trainer(
        cfg,
        run_name=run_name,
        drive_root=drive_root,
        smoke=smoke,
        data_config_path=data_config_path,
        results_root=results_root,
        cache_dir=cache_dir,
        max_steps=max_steps,
    )
    processor = trainer._artst_processor  # type: ignore[attr-defined]
    tokenizer = trainer._artst_tokenizer  # type: ignore[attr-defined]
    raw_train_ds = trainer._raw_train_dataset  # type: ignore[attr-defined]
    base_model_name_or_path = str(
        getattr(trainer.model, "name_or_path", cfg["model"]["pretrained_id"])
    )

    # Step 1: Safe resume discovery (never pass resume_from_checkpoint=True blindly)
    resume_ckpt: str | None = None
    if resume and output_dir.is_dir():
        resume_ckpt = get_last_checkpoint(str(output_dir))

    # Step 2: Train
    t0 = time.perf_counter()
    train_output = trainer.train(resume_from_checkpoint=resume_ckpt)
    wall_clock_min = (time.perf_counter() - t0) / 60.0

    # Step 3: Save self-contained final_best/ (weights + processor + tokenizer+spm_char.model + state)
    final_best_dir = save_artst_final_best(trainer, processor, tokenizer, output_dir)

    # Step 4: Evaluate best checkpoint on full cv18_val and a 300-clip train probe (no aug)
    full_val_raw = load_val_dataset(
        subset="full",
        data_config_path=data_config_path,
        cache_dir=cache_dir,
    )
    _assert_allowed_dataset_split(full_val_raw, "cv18_validation")
    if smoke:
        full_val_raw = full_val_raw.select(range(min(64, len(full_val_raw))))
    full_val_eval = full_val_raw.with_transform(make_artst_transform(processor, augmentor=None))
    val_full_metrics = trainer.evaluate(eval_dataset=full_val_eval, metric_key_prefix="val_full")

    probe_n = min(64 if smoke else 300, len(raw_train_ds))
    train_probe_ds = raw_train_ds.select(range(probe_n)).with_transform(
        make_artst_transform(processor, augmentor=None)
    )
    train_probe_metrics = trainer.evaluate(
        eval_dataset=train_probe_ds,
        metric_key_prefix="train_probe",
    )

    best_step = _extract_best_step(trainer.state)
    best_val_mini_wer = (
        float(trainer.state.best_metric) if trainer.state.best_metric is not None else None
    )
    planned_epochs = 1.0 if smoke else float(cfg["training"]["num_train_epochs"])
    reached_epoch = float(trainer.state.epoch or 0.0)
    early_stopped = bool(
        trainer.state.max_steps > 0 and trainer.state.global_step < trainer.state.max_steps
    ) or (max_steps is None and not smoke and reached_epoch + 1e-3 < planned_epochs)

    samples_per_sec = float(train_output.metrics.get("train_samples_per_second", 0.0))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    precision_mode = (
        "bf16"
        if trainer.args.bf16
        else ("fp32_tf32" if bool(getattr(trainer.args, "tf32", False)) else "fp32")
    )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "model_name_or_path": base_model_name_or_path,
        "manifest": run_cfg.get("manifest"),
        "n_train_clips": len(raw_train_ds),
        "epochs_planned": planned_epochs,
        "epochs_completed": round(reached_epoch, 4),
        "global_step": int(trainer.state.global_step),
        "best_step": best_step,
        "best_val_mini_wer": round(best_val_mini_wer, 4) if best_val_mini_wer is not None else None,
        "val_full_wer": round(float(val_full_metrics["val_full_wer"]), 4),
        "val_full_cer": round(float(val_full_metrics["val_full_cer"]), 4),
        "train_probe_wer": round(float(train_probe_metrics["train_probe_wer"]), 4),
        "train_probe_clips": probe_n,
        "early_stopped": early_stopped,
        "wall_clock_min": round(wall_clock_min, 3),
        "samples_per_sec": round(samples_per_sec, 3),
        "precision_mode": precision_mode,
        "resumed_from_checkpoint": resume_ckpt,
        "final_best_dir": str(final_best_dir),
        "spm_char_model_present": (final_best_dir / "spm_char.model").exists(),
        "gpu": gpu_name,
        "hardware_profile": cfg["hardware_profile"],
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "jiwer": getattr(jiwer, "__version__", "unknown"),
        },
        "seed": seed,
        "cfg": cfg,
    }

    save_json(summary, results_dir / "train_summary.json")
    save_json(summary, output_dir / "train_summary.json")

    # Step 5: Opt-in cleanup only (D9 keeps checkpoints by default)
    if cleanup:
        cleanup_checkpoints(output_dir, keep=("final_best",))

    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Track B ArTST fine-tuning CLI.")
    parser.add_argument(
        "--runs",
        type=str,
        required=True,
        help="Comma-separated run names from artst_config.yaml (e.g. artst_full,artst_full_lr2e5).",
    )
    parser.add_argument("--config", type=str, default="configs/artst_config.yaml")
    parser.add_argument("--data-config", type=str, default="configs/data_config.yaml")
    parser.add_argument(
        "--drive-root",
        type=str,
        default="/content/drive/MyDrive/Arabic_ASR_Phase2",
    )
    parser.add_argument("--results-root", type=str, default="results")
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--hardware", type=str, default=None, choices=["a100", "l4"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--fp32-tf32",
        action="store_true",
        help="Fallback precision mode (bf16=False, tf32=True) per §5.2.",
    )
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args(argv)

    run_names = [r.strip() for r in args.runs.split(",") if r.strip()]
    for run_name in run_names:
        summary = train_one_run(
            run_name,
            config_path=args.config,
            data_config_path=args.data_config,
            drive_root=args.drive_root,
            results_root=args.results_root,
            cache_dir=args.cache_dir,
            hardware=args.hardware,
            resume=not args.no_resume,
            smoke=args.smoke,
            max_steps=args.max_steps,
            fp32_tf32=args.fp32_tf32,
            cleanup=args.cleanup,
        )
        print(
            f"[{run_name}] best_step={summary['best_step']} "
            f"best_val_mini_wer={summary['best_val_mini_wer']} "
            f"val_full_wer={summary['val_full_wer']} "
            f"train_probe_wer={summary['train_probe_wer']} "
            f"samples/s={summary['samples_per_sec']} "
            f"precision={summary['precision_mode']}"
        )


if __name__ == "__main__":
    main()

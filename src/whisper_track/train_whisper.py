"""Track A (Paper 1: N-Shot Whisper) training pipeline and CLI.

Implements docs/PHASE2_PLAN.md (§4.2, §7.1, §7.2):
- Independent fresh start per N-shot run (set_global_seed + base openai/whisper-small)
- Hardware-profiled effective batch size = 32 (A100/L4) with non-reentrant grad checkpointing
- Train-only WorkerSeededAugmentor; val_mini in-loop early stopping; full cv18_val + 300-clip
  unaugmented train probe scored once on the best checkpoint
- Self-contained final_best/ (weights + processor + generation_config + trainer_state.json)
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

from src.common.io_utils import ensure_dir, load_json, save_json, set_global_seed
from src.common.train_data import WorkerSeededAugmentor, load_train_dataset, load_val_dataset
from src.evaluation.metrics import build_hf_compute_metrics
from src.whisper_track.model_whisper import (
    WhisperDataCollator,
    load_model,
    load_processor,
    load_whisper_config,
    make_whisper_transform,
)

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


class _Step1EncoderGradProbe:
    """Attach a one-shot hook to encoder.layers[0].self_attn.q_proj.weight to verify grad flow."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.grad_norm_step1: float | None = None
        self._handle: Any = None
        try:
            target = model.model.encoder.layers[0].self_attn.q_proj.weight  # type: ignore[union-attr]
        except AttributeError:
            target = None

        if target is not None and target.requires_grad:

            def _hook(grad: torch.Tensor) -> torch.Tensor:
                if self.grad_norm_step1 is None and grad is not None:
                    self.grad_norm_step1 = float(grad.detach().float().norm().item())
                return grad

            self._handle = target.register_hook(_hook)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def build_training_args(
    cfg: dict[str, Any],
    run_name: str,
    output_dir: PathLike,
    smoke: bool = False,
    max_steps: int | None = None,
) -> Seq2SeqTrainingArguments:
    """Construct ``Seq2SeqTrainingArguments`` strictly from ``whisper_config.yaml`` (§4.2)."""
    tcfg = cfg["training"]
    seed = int(tcfg.get("seed", 42))
    out_dir = str(output_dir)

    use_bf16 = _resolve_bf16_flag(bool(tcfg.get("bf16", True)))
    requested_optim = str(tcfg.get("optim", "adamw_torch_fused"))
    optim = (
        requested_optim
        if (torch.cuda.is_available() or requested_optim != "adamw_torch_fused")
        else "adamw_torch"
    )

    num_workers = int(tcfg.get("dataloader_num_workers", 4))
    if smoke:
        num_workers = 0
    persistent_workers = bool(tcfg.get("dataloader_persistent_workers", True)) if num_workers > 0 else False
    prefetch_factor = int(tcfg.get("dataloader_prefetch_factor", 4)) if num_workers > 0 else None

    grad_ckpt_kwargs = dict(tcfg.get("gradient_checkpointing_kwargs") or {})
    grad_ckpt_kwargs["use_reentrant"] = False  # Always enforced (B1)

    eval_steps = 10 if smoke else int(tcfg.get("eval_steps", 200))
    save_steps = 10 if smoke else int(tcfg.get("save_steps", 200))
    logging_steps = 5 if smoke else int(tcfg.get("logging_steps", 25))
    resolved_max_steps = int(max_steps) if max_steps is not None else (20 if smoke else -1)
    num_epochs = 1.0 if smoke else float(tcfg.get("num_train_epochs", 5))

    report_to = ["tensorboard"] if _tensorboard_available() else []

    kwargs: dict[str, Any] = {
        "output_dir": out_dir,
        "run_name": run_name,
        "do_train": True,
        "do_eval": True,
        "predict_with_generate": True,
        "generation_max_length": int(tcfg.get("generation_max_length", 225)),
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
        "gradient_checkpointing_kwargs": grad_ckpt_kwargs,
        "optim": optim,
        "report_to": report_to,
        "dataloader_num_workers": num_workers,
        "dataloader_persistent_workers": persistent_workers,
        "seed": seed,
        "data_seed": seed,
    }
    if prefetch_factor is not None:
        kwargs["dataloader_prefetch_factor"] = prefetch_factor

    # Support both transformers 4.46+ (warmup_ratio, group_by_length) and 5.x
    valid_params = set(inspect.signature(Seq2SeqTrainingArguments.__init__).parameters)
    if "group_by_length" in valid_params:
        kwargs["group_by_length"] = False
    warmup_ratio = float(tcfg.get("warmup_ratio", 0.1))
    if "warmup_ratio" in valid_params:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in valid_params:
        kwargs["warmup_steps"] = warmup_ratio

    return Seq2SeqTrainingArguments(**kwargs)


def _resolve_run_dirs(
    drive_root: PathLike,
    results_root: PathLike,
    run_name: str,
    smoke: bool,
) -> tuple[Path, Path]:
    """Keep smoke artifacts strictly isolated under ``_smoke/`` (never production dirs)."""
    if smoke:
        output_dir = Path(drive_root) / "checkpoints" / "_smoke" / run_name
        results_dir = Path(results_root) / "whisper" / "_smoke" / run_name
    else:
        output_dir = Path(drive_root) / "checkpoints" / run_name
        results_dir = Path(results_root) / "whisper" / run_name
    return output_dir, results_dir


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
    train_dataset: Any | None = None,
    eval_dataset: Any | None = None,
) -> Seq2SeqTrainer:
    """Assemble ``Seq2SeqTrainer`` for a single Whisper N-shot run (§4.2)."""
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    run_cfg = cfg.get("run", {})
    seed = int(tcfg.get("seed", 42))

    output_dir, results_dir = _resolve_run_dirs(drive_root, results_root, run_name, smoke)
    ensure_dir(output_dir)
    ensure_dir(results_dir)

    if processor is None:
        processor = load_processor(mcfg["pretrained_id"], cache_dir=cache_dir)

    if model is None:
        model = load_model(
            mcfg["pretrained_id"],
            freeze_conv_stem=bool(mcfg.get("freeze_feature_encoder", True)),
            dropout=float(mcfg.get("dropout", 0.1)),
            spec_augment=mcfg.get("spec_augment"),
            gradient_checkpointing=bool(tcfg.get("gradient_checkpointing", False)),
            cache_dir=cache_dir,
            finetuned=True,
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
        make_whisper_transform(processor, augmentor=train_augmentor)
    )
    eval_ds_transformed = eval_dataset.with_transform(
        make_whisper_transform(processor, augmentor=None)
    )

    decoder_start_id = int(model.config.decoder_start_token_id)
    collator = WhisperDataCollator(processor=processor, decoder_start_token_id=decoder_start_id)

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
        processing_class=processor.feature_extractor,
        compute_metrics=build_hf_compute_metrics(
            processor.tokenizer,
            data_config_path=data_config_path,
        ),
        callbacks=callbacks,
    )
    # Attach processor reference for final_best saving
    trainer._whisper_processor = processor  # type: ignore[attr-defined]
    trainer._raw_train_dataset = train_dataset  # type: ignore[attr-defined]
    return trainer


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
    config_path: PathLike = "configs/whisper_config.yaml",
    data_config_path: PathLike = "configs/data_config.yaml",
    drive_root: PathLike = "/content/drive/MyDrive/Arabic_ASR_Phase2",
    results_root: PathLike = "results",
    cache_dir: str | None = None,
    hardware: str | None = None,
    resume: bool = True,
    smoke: bool = False,
    max_steps: int | None = None,
    cleanup: bool = False,
) -> dict[str, Any]:
    """Execute one independent Whisper N-shot training run end-to-end (§4.2 steps 0->5)."""
    cfg = load_whisper_config(config_path, run_name=run_name, hardware=hardware)
    run_cfg = cfg["run"]
    if run_cfg.get("train", True) is False:
        raise ValueError(f"Run {run_name!r} is marked train=false (evaluation-only baseline).")

    # Step 0: Fresh start per run — seed first, then load base pretrained_id inside make_trainer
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
    processor = trainer._whisper_processor  # type: ignore[attr-defined]
    raw_train_ds = trainer._raw_train_dataset  # type: ignore[attr-defined]
    base_model_name_or_path = str(getattr(trainer.model, "name_or_path", cfg["model"]["pretrained_id"]))

    grad_probe = _Step1EncoderGradProbe(trainer.model)

    # Step 1: Safe resume discovery (never pass resume_from_checkpoint=True blindly)
    resume_ckpt: str | None = None
    if resume and output_dir.is_dir():
        resume_ckpt = get_last_checkpoint(str(output_dir))

    start_step = int(trainer.state.global_step)
    if resume_ckpt is not None:
        ckpt_state_path = Path(resume_ckpt) / "trainer_state.json"
        if ckpt_state_path.exists():
            start_step = int(load_json(ckpt_state_path).get("global_step", start_step))

    # Step 2: Train
    t0 = time.perf_counter()
    try:
        train_output = trainer.train(resume_from_checkpoint=resume_ckpt)
    finally:
        grad_probe.close()
    wall_clock_min = (time.perf_counter() - t0) / 60.0

    if trainer.state.global_step > start_step:
        assert (
            grad_probe.grad_norm_step1 is not None and grad_probe.grad_norm_step1 > 0.0
        ), (
            "Encoder layer-0 gradient flow check failed (B1): "
            f"grad_norm_encoder_layer0_step1={grad_probe.grad_norm_step1}"
        )

    # Step 3: Save self-contained final_best/ + copy trainer_state.json
    final_best_dir = ensure_dir(output_dir / "final_best")
    trainer.save_model(str(final_best_dir))
    processor.save_pretrained(str(final_best_dir))
    trainer.model.generation_config.save_pretrained(str(final_best_dir))

    root_state_path = output_dir / "trainer_state.json"
    trainer.state.save_to_json(str(root_state_path))
    shutil.copy2(root_state_path, final_best_dir / "trainer_state.json")

    # Step 4: Evaluate best checkpoint on full cv18_val and a 300-clip train probe (no aug)
    full_val_raw = load_val_dataset(
        subset="full",
        data_config_path=data_config_path,
        cache_dir=cache_dir,
    )
    _assert_allowed_dataset_split(full_val_raw, "cv18_validation")
    if smoke:
        full_val_raw = full_val_raw.select(range(min(64, len(full_val_raw))))
    full_val_eval = full_val_raw.with_transform(make_whisper_transform(processor, augmentor=None))
    val_full_metrics = trainer.evaluate(eval_dataset=full_val_eval, metric_key_prefix="val_full")

    probe_n = min(64 if smoke else 300, len(raw_train_ds))
    train_probe_ds = raw_train_ds.select(range(probe_n)).with_transform(
        make_whisper_transform(processor, augmentor=None)
    )
    train_probe_metrics = trainer.evaluate(
        eval_dataset=train_probe_ds,
        metric_key_prefix="train_probe",
    )

    best_step = _extract_best_step(trainer.state)
    best_val_mini_wer = (
        float(trainer.state.best_metric)
        if trainer.state.best_metric is not None
        else None
    )
    planned_epochs = 1.0 if smoke else float(cfg["training"]["num_train_epochs"])
    reached_epoch = float(trainer.state.epoch or 0.0)
    early_stopped = bool(
        trainer.state.max_steps > 0 and trainer.state.global_step < trainer.state.max_steps
    ) or (max_steps is None and not smoke and reached_epoch + 1e-3 < planned_epochs)

    samples_per_sec = float(train_output.metrics.get("train_samples_per_second", 0.0))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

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
        "grad_norm_encoder_layer0_step1": grad_probe.grad_norm_step1,
        "resumed_from_checkpoint": resume_ckpt,
        "final_best_dir": str(final_best_dir),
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
    parser = argparse.ArgumentParser(description="Track A N-Shot Whisper training CLI.")
    parser.add_argument(
        "--runs",
        type=str,
        required=True,
        help="Comma-separated run names from whisper_config.yaml (e.g. whisper_1h,whisper_full).",
    )
    parser.add_argument("--config", type=str, default="configs/whisper_config.yaml")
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
            cleanup=args.cleanup,
        )
        print(
            f"[{run_name}] best_step={summary['best_step']} "
            f"best_val_mini_wer={summary['best_val_mini_wer']} "
            f"val_full_wer={summary['val_full_wer']} "
            f"train_probe_wer={summary['train_probe_wer']} "
            f"samples/s={summary['samples_per_sec']} "
            f"grad_norm_enc0={summary['grad_norm_encoder_layer0_step1']}"
        )


if __name__ == "__main__":
    main()

"""Pre-launch training-safety and interface checks for Track A (Whisper) per Gate G3."""

from __future__ import annotations

import hashlib
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from datasets import Dataset
from transformers import (
    SpeechT5Config,
    SpeechT5ForSpeechToText,
    WhisperConfig,
    WhisperForConditionalGeneration,
)

from src.artst_track import infer_artst, train_artst
from src.artst_track.infer_artst import ArTSTTranscriber
from src.artst_track.model_artst import apply_artst_model_settings, load_artst_config
from src.artst_track.train_artst import (
    build_training_args as build_artst_training_args,
)
from src.artst_track.train_artst import (
    make_trainer as make_artst_trainer,
)
from src.artst_track.train_artst import save_artst_final_best
from src.common.io_utils import set_global_seed
from src.whisper_track import infer_whisper, train_whisper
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
    load_whisper_config,
    make_whisper_transform,
)
from src.whisper_track.train_whisper import build_training_args, make_trainer


def _make_tiny_whisper() -> WhisperForConditionalGeneration:
    cfg = WhisperConfig(
        vocab_size=128,
        num_mel_bins=80,
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_source_positions=1500,
        max_target_positions=64,
        decoder_start_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    model = WhisperForConditionalGeneration(cfg)
    model.generation_config.suppress_tokens = [10, 11, 12]
    model.generation_config.begin_suppress_tokens = [2, 22]
    return model


def test_whisper_train_script_has_zero_test_split_references():
    """G3 static grep: Test 1-4 must never be referenced in src/*_track/train_*.py."""
    src_text = Path("src/whisper_track/train_whisper.py").read_text(encoding="utf-8")
    pattern = re.compile(r"cv18_test|load_test_dataset|test_[1-4]_")
    matches = pattern.findall(src_text)
    assert matches == [], f"Forbidden test reference(s) found in train_whisper.py: {matches}"


def test_whisper_config_invariants_and_deltas():
    for hw in ("a100", "l4"):
        for run_name in (
            "whisper_1h",
            "whisper_2h",
            "whisper_4h",
            "whisper_8h",
            "whisper_16h",
            "whisper_full",
            "whisper_4h_noaug",
            "whisper_1h_seed43",
            "whisper_1h_seed44",
        ):
            cfg = load_whisper_config("configs/whisper_config.yaml", run_name=run_name, hardware=hw)
            tcfg = cfg["training"]
            assert tcfg["per_device_train_batch_size"] * tcfg["gradient_accumulation_steps"] == 32
            assert "label_smoothing_factor" not in tcfg
            assert tcfg["generation_max_length"] == 225
            assert tcfg["gradient_checkpointing_kwargs"]["use_reentrant"] is False
            assert cfg["decoding"]["greedy"]["max_new_tokens"] == 440
            assert cfg["decoding"]["beam"]["max_new_tokens"] == 440
            if hw == "a100":
                assert tcfg["gradient_checkpointing"] is False
                assert tcfg["per_device_eval_batch_size"] == 32
            else:
                assert tcfg["gradient_checkpointing"] is True
                assert tcfg["per_device_eval_batch_size"] == 16

    noaug = load_whisper_config("configs/whisper_config.yaml", run_name="whisper_4h_noaug", hardware="l4")
    assert noaug["training"]["augmentation"] is False


def test_whisper_model_config_and_suppress_tokens_rules():
    # Fine-tuned model: use_cache=False (even with grad_ckpt=False), suppress_tokens=[], begin_suppress intact
    m_ft = apply_whisper_model_settings(
        _make_tiny_whisper(),
        freeze_conv_stem=True,
        dropout=0.1,
        gradient_checkpointing=False,
        finetuned=True,
    )
    assert m_ft.config.use_cache is False
    assert m_ft.config.dropout == pytest.approx(0.1)
    assert m_ft.config.apply_spec_augment is True
    assert m_ft.generation_config.language == "arabic"
    assert m_ft.generation_config.task == "transcribe"
    assert m_ft.generation_config.forced_decoder_ids is None
    assert m_ft.generation_config.use_cache is True
    assert m_ft.generation_config.suppress_tokens == []
    assert m_ft.generation_config.begin_suppress_tokens == [2, 22]

    # Zero-shot model: keeps STOCK suppress_tokens and begin_suppress_tokens
    m_zs = apply_whisper_model_settings(
        _make_tiny_whisper(),
        freeze_conv_stem=True,
        gradient_checkpointing=False,
        finetuned=False,
    )
    assert m_zs.config.use_cache is False
    assert m_zs.generation_config.suppress_tokens == [10, 11, 12]
    assert m_zs.generation_config.begin_suppress_tokens == [2, 22]

    spec = configure_generation(m_zs, decoding_mode="beam_5", max_new_tokens=440, finetuned=False)
    assert spec.name == "beam_5" and spec.num_beams == 5
    assert m_zs.generation_config.suppress_tokens == [10, 11, 12]
    assert m_zs.generation_config.begin_suppress_tokens == [2, 22]
    assert m_zs.generation_config.max_length is None
    assert m_zs.generation_config.max_new_tokens == 440


def test_build_training_args_enforces_non_reentrant_and_seq2seq_settings(tmp_path):
    cfg = load_whisper_config("configs/whisper_config.yaml", run_name="whisper_1h", hardware="l4")
    args = build_training_args(cfg, run_name="whisper_1h", output_dir=tmp_path / "ckpt", smoke=True)
    assert args.gradient_checkpointing_kwargs == {"use_reentrant": False}
    assert args.predict_with_generate is True
    assert args.remove_unused_columns is False
    if hasattr(args, "group_by_length"):
        assert args.group_by_length is False
    assert args.metric_for_best_model == "wer"
    assert args.greater_is_better is False
    assert args.generation_max_length == 225
    assert args.generation_num_beams == 1
    assert args.save_total_limit == 2


def test_no_augmentor_on_eval_and_reject_disallowed_dataset(tmp_path, monkeypatch):
    captured_augmentors: list[object] = []
    real_make_tf = train_whisper.make_whisper_transform

    def _spy_make_tf(processor, augmentor, max_label_tokens=200):
        captured_augmentors.append(augmentor)
        return real_make_tf(processor, augmentor, max_label_tokens=max_label_tokens)

    monkeypatch.setattr(train_whisper, "make_whisper_transform", _spy_make_tf)

    class _MiniFE:
        def __call__(self, arr, sampling_rate=16000):
            return SimpleNamespace(input_features=np.zeros((1, 80, 3000), dtype=np.float32))

        def pad(self, feats, return_tensors="pt"):
            return {"input_features": torch.zeros((len(feats), 80, 3000), dtype=torch.float32)}

    class _MiniTok:
        pad_token_id = 2

        def __call__(self, text):
            return SimpleNamespace(input_ids=[1, 5, 6, 2])

        def pad(self, feats, return_tensors="pt"):
            return {
                "input_ids": torch.tensor([f["input_ids"] for f in feats], dtype=torch.long),
                "attention_mask": torch.ones((len(feats), 4), dtype=torch.long),
            }

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["مرحبا"] * len(ids)

    stub_proc = SimpleNamespace(feature_extractor=_MiniFE(), tokenizer=_MiniTok())
    model = apply_whisper_model_settings(_make_tiny_whisper(), gradient_checkpointing=False)

    train_ds = Dataset.from_dict(
        {"dataset": ["cv18_train", "cv18_train"], "reference_norm": ["مرحبا", "اهلا"]}
    )
    val_ds = Dataset.from_dict(
        {"dataset": ["cv18_validation", "cv18_validation"], "reference_norm": ["مرحبا", "اهلا"]}
    )
    bad_ds = Dataset.from_dict(
        {"dataset": ["cv18_test", "cv18_test"], "reference_norm": ["مرحبا", "اهلا"]}
    )

    cfg = load_whisper_config("configs/whisper_config.yaml", run_name="whisper_1h", hardware="l4")
    trainer = make_trainer(
        cfg,
        run_name="whisper_1h",
        drive_root=tmp_path / "drive",
        results_root=tmp_path / "results",
        smoke=True,
        model=model,
        processor=stub_proc,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    assert Path(trainer.args.output_dir) == tmp_path / "drive" / "checkpoints" / "_smoke" / "whisper_1h"
    assert (tmp_path / "results" / "whisper" / "_smoke" / "whisper_1h").is_dir()
    assert not (tmp_path / "drive" / "checkpoints" / "whisper_1h").exists()
    assert not (tmp_path / "results" / "whisper" / "whisper_1h").exists()
    assert len(captured_augmentors) == 2
    assert captured_augmentors[0] is not None  # train receives WorkerSeededAugmentor
    assert captured_augmentors[1] is None      # eval NEVER receives augmentor

    # Runtime guard must reject test split
    with pytest.raises(ValueError, match="Disallowed dataset"):
        make_trainer(
            cfg,
            run_name="whisper_1h",
            drive_root=tmp_path / "drive",
            results_root=tmp_path / "results",
            smoke=True,
            model=model,
            processor=stub_proc,
            train_dataset=train_ds,
            eval_dataset=bad_ds,
        )


def test_fresh_seed_produces_identical_initial_weights():
    def _weight_hash() -> str:
        set_global_seed(42)
        m = _make_tiny_whisper()
        h = hashlib.sha256()
        for p in m.parameters():
            h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    assert _weight_hash() == _weight_hash()


def test_labels_roundtrip_equals_reference_norm_on_50_train_rows():
    """G3 check: decoded label ids of 50 train rows equal reference_norm after stripping prefix/EOT."""
    df = pd.read_csv("results/manifests/cv18_train_1h.csv").head(50)
    texts = df["reference_norm"].astype(str).tolist()

    # Deterministic reversible word-level stub tokenizer mirroring Whisper prefix+EOT layout
    sot, ar, transcribe, nots, eot = 1, 2, 3, 4, 5
    special = {sot, ar, transcribe, nots, eot, -100}
    w2i: dict[str, int] = {}
    i2w: dict[int, str] = {}
    next_id = 10
    for t in texts:
        for tok in t.split():
            if tok not in w2i:
                w2i[tok] = next_id
                i2w[next_id] = tok
                next_id += 1

    class _RevTok:
        pad_token_id = eot

        def __call__(self, text: str):
            return SimpleNamespace(input_ids=[sot, ar, transcribe, nots, *[w2i[w] for w in text.split()], eot])

        def pad(self, feats, return_tensors="pt"):
            seqs = [f["input_ids"] for f in feats]
            mx = max(len(s) for s in seqs)
            ids = [s + [eot] * (mx - len(s)) for s in seqs]
            mask = [[1] * len(s) + [0] * (mx - len(s)) for s in seqs]
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}

        def decode(self, ids: list[int]) -> str:
            return " ".join(i2w[i] for i in ids if i not in special)

    class _DummyFE:
        def __call__(self, arr, sampling_rate=16000):
            return SimpleNamespace(input_features=np.zeros((1, 80, 3000), dtype=np.float32))

        def pad(self, feats, return_tensors="pt"):
            return {"input_features": torch.zeros((len(feats), 80, 3000), dtype=torch.float32)}

    proc = SimpleNamespace(feature_extractor=_DummyFE(), tokenizer=_RevTok())
    tf = make_whisper_transform(proc, augmentor=None)
    collator = WhisperDataCollator(processor=proc, decoder_start_token_id=sot)

    batch_in = {
        "audio": [{"array": np.zeros(1600, dtype=np.float32)} for _ in texts],
        "reference_norm": texts,
    }
    transformed = tf(batch_in)
    rows = [
        {"input_features": f, "labels": l}
        for f, l in zip(transformed["input_features"], transformed["labels"])
    ]
    collated = collator(rows)
    decoded = [proc.tokenizer.decode(row.tolist()) for row in collated["labels"]]
    assert decoded == texts


def test_infer_whisper_interface_and_repetition_guard():
    # Exact 4-arg signature for transcribe_audio (REPO_STRUCTURE §4)
    sig = inspect.signature(transcribe_audio)
    assert list(sig.parameters.keys()) == [
        "audio_path_or_array",
        "sampling_rate",
        "decoding_mode",
        "num_beams",
    ]
    # Default repetition_guard must be False on load_transcriber
    lt_sig = inspect.signature(load_transcriber)
    assert lt_sig.parameters["repetition_guard"].default is False

    # Repetition guard unit checks
    clean_text, triggered = truncate_repetition_loop("الذكاء الاصطناعي يغير العالم")
    assert clean_text == "الذكاء الاصطناعي يغير العالم" and triggered is False

    loop_text = "مرحبا بكم في مصر في مصر في مصر"
    fixed, triggered = truncate_repetition_loop(loop_text)
    assert triggered is True
    assert fixed == "مرحبا بكم في مصر"

    # End-to-end WhisperTranscriber + transcribe_audio with tiny mock processor/model
    class _StubModel:
        dtype = torch.float32

        def __init__(self) -> None:
            self.generation_config = SimpleNamespace(
                language="arabic",
                task="transcribe",
                forced_decoder_ids=None,
                use_cache=True,
                suppress_tokens=[],
                begin_suppress_tokens=[2],
                num_beams=1,
                max_new_tokens=440,
            )

        def generate(self, input_features, num_return_sequences=1, **kwargs):
            bsz = input_features.shape[0]
            return torch.ones((bsz * num_return_sequences, 4), dtype=torch.long)

    class _StubProc:
        class _FE:
            def __call__(self, arrays, sampling_rate=16000, return_tensors="pt"):
                return {"input_features": torch.zeros((len(arrays), 80, 3000), dtype=torch.float32)}

        feature_extractor = _FE()

        def batch_decode(self, seqs, skip_special_tokens=True):
            return ["أحمد ذهب ذهب ذهب"] * len(seqs)

    transcriber = WhisperTranscriber(
        model=_StubModel(),  # type: ignore[arg-type]
        processor=_StubProc(),  # type: ignore[arg-type]
        model_name="whisper_small_full",
        device=torch.device("cpu"),
        repetition_guard=False,
    )

    raw_out = transcriber.transcribe_batch([np.zeros(1600, dtype=np.float32)], decoding_mode="greedy")[0]
    assert set(raw_out.keys()) == {"text", "normalized_text", "latency_sec", "model", "alternatives"}
    assert raw_out["text"] == "أحمد ذهب ذهب ذهب"
    assert raw_out["normalized_text"] == "احمد ذهب ذهب ذهب"

    guarded_out = transcriber.transcribe_batch(
        [np.zeros(1600, dtype=np.float32)], decoding_mode="greedy", repetition_guard=True
    )[0]
    assert guarded_out["guard_triggered"] is True
    assert guarded_out["text"] == "أحمد ذهب"
    assert guarded_out["normalized_text"] == "احمد ذهب"

    # Thread-safe default transcriber + beam alternatives
    prev = infer_whisper._DEFAULT_TRANSCRIBER
    try:
        set_default_transcriber(transcriber)
        res_beam = transcribe_audio(np.zeros(1600, dtype=np.float32), 16000, "beam", 5)
        assert len(res_beam["alternatives"]) == 3
        res_greedy = transcribe_audio(np.zeros(1600, dtype=np.float32), 16000, "greedy", 5)
        assert res_greedy["alternatives"] == []
    finally:
        infer_whisper._DEFAULT_TRANSCRIBER = prev


# ---------------------------------------------------------------------------
# Track B (ArTST) Gate G3 Safety & Interface Checks
# ---------------------------------------------------------------------------


def _make_tiny_artst() -> SpeechT5ForSpeechToText:
    cfg = SpeechT5Config(
        vocab_size=64,
        hidden_size=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        conv_dim=(16, 16),
        conv_stride=(5, 2),
        conv_kernel=(10, 3),
        feat_extract_norm="layer",
        max_text_positions=450,
    )
    return SpeechT5ForSpeechToText(cfg)


def test_artst_train_script_has_zero_test_split_references():
    """G3 static grep: Test 1-4 must never be referenced in src/artst_track/train_artst.py."""
    src_text = Path("src/artst_track/train_artst.py").read_text(encoding="utf-8")
    pattern = re.compile(r"cv18_test|load_test_dataset|test_[1-4]_")
    matches = pattern.findall(src_text)
    assert matches == [], f"Forbidden test reference(s) found in train_artst.py: {matches}"


def test_artst_config_invariants_and_deltas():
    for hw in ("a100", "l4"):
        for run_name in ("artst_full", "artst_full_lr2e5", "artst_4h", "artst_16h"):
            cfg = load_artst_config("configs/artst_config.yaml", run_name=run_name, hardware=hw)
            tcfg = cfg["training"]
            assert cfg["model"]["freeze_feature_encoder"] is True
            assert tcfg["per_device_train_batch_size"] * tcfg["gradient_accumulation_steps"] == 32
            assert tcfg["per_device_eval_batch_size"] == 32
            assert tcfg["gradient_checkpointing"] is False
            assert tcfg["generation_max_length"] == 200
            assert tcfg["length_column_name"] == "input_length"
            assert "label_smoothing_factor" not in tcfg
            assert cfg["decoding"]["greedy"]["max_length"] == 450
            assert cfg["decoding"]["beam"]["max_length"] == 450
            assert cfg["decoding"]["beam_paper"]["max_length"] == 450

    lr2e5 = load_artst_config("configs/artst_config.yaml", run_name="artst_full_lr2e5", hardware="l4")
    assert lr2e5["training"]["learning_rate"] == pytest.approx(2.0e-5)


def test_artst_trainer_smoke_isolation_no_eval_aug_and_spm_save_reload(tmp_path, monkeypatch):
    captured_augmentors: list[object] = []
    real_make_tf = train_artst.make_artst_transform

    def _spy_make_tf(processor, augmentor):
        captured_augmentors.append(augmentor)
        return real_make_tf(processor, augmentor)

    monkeypatch.setattr(train_artst, "make_artst_transform", _spy_make_tf)

    # Create a real dummy spm_char.model file on disk to verify save_artst_final_best preserves it
    spm_src = tmp_path / "source_spm" / "spm_char.model"
    spm_src.parent.mkdir(parents=True, exist_ok=True)
    spm_src.write_bytes(b"DUMMY_SPM_CHAR_MODEL_BYTES")

    class _StubTok:
        pad_token_id = 1
        vocab_file = str(spm_src)

        def save_pretrained(self, save_dir: str) -> None:
            Path(save_dir, "tokenizer_config.json").write_text("{}", encoding="utf-8")
            Path(save_dir, "special_tokens_map.json").write_text("{}", encoding="utf-8")

        def pad(self, feats, return_tensors="pt"):
            return {
                "input_ids": torch.tensor([f["input_ids"] for f in feats], dtype=torch.long),
                "attention_mask": torch.ones((len(feats), 3), dtype=torch.long),
            }

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["مرحبا"] * len(ids)

    class _StubProc:
        def __init__(self, tok) -> None:
            self.tokenizer = tok
            self.feature_extractor = SimpleNamespace(
                pad=lambda feats, **kw: {
                    "input_values": torch.zeros((len(feats), 800), dtype=torch.float32),
                    "attention_mask": torch.ones((len(feats), 800), dtype=torch.long),
                }
            )

        def save_pretrained(self, save_dir: str) -> None:
            Path(save_dir, "preprocessor_config.json").write_text("{}", encoding="utf-8")

    tok = _StubTok()
    proc = _StubProc(tok)
    model = apply_artst_model_settings(_make_tiny_artst(), freeze_feature_encoder=True)

    train_ds = Dataset.from_dict(
        {
            "dataset": ["cv18_train", "cv18_train"],
            "reference_norm": ["مرحبا", "اهلا"],
            "input_length": [16000, 32000],
        }
    )
    val_ds = Dataset.from_dict(
        {"dataset": ["cv18_validation", "cv18_validation"], "reference_norm": ["مرحبا", "اهلا"]}
    )
    bad_ds = Dataset.from_dict(
        {"dataset": ["cv18_test", "cv18_test"], "reference_norm": ["مرحبا", "اهلا"]}
    )
    missing_len_ds = Dataset.from_dict(
        {"dataset": ["cv18_train", "cv18_train"], "reference_norm": ["مرحبا", "اهلا"]}
    )

    cfg = load_artst_config("configs/artst_config.yaml", run_name="artst_full", hardware="l4")
    args = build_artst_training_args(cfg, run_name="artst_full", output_dir=tmp_path / "args", smoke=True)
    assert args.length_column_name == "input_length"
    assert args.generation_max_length == 200
    assert args.remove_unused_columns is False
    assert args.metric_for_best_model == "wer"
    assert args.greater_is_better is False

    trainer = make_artst_trainer(
        cfg,
        run_name="artst_full",
        drive_root=tmp_path / "drive",
        results_root=tmp_path / "results",
        smoke=True,
        model=model,
        processor=proc,
        tokenizer=tok,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    # _smoke/ isolation
    expected_ckpt = tmp_path / "drive" / "checkpoints" / "_smoke" / "artst_full"
    assert Path(trainer.args.output_dir) == expected_ckpt
    assert (tmp_path / "results" / "artst" / "_smoke" / "artst_full").is_dir()
    assert not (tmp_path / "drive" / "checkpoints" / "artst_full").exists()
    assert not (tmp_path / "results" / "artst" / "artst_full").exists()

    # processing_class set + train-only augmentor
    assert trainer.processing_class is proc
    assert len(captured_augmentors) == 2
    assert captured_augmentors[0] is not None
    assert captured_augmentors[1] is None

    # spm_char.model + weights + processor + trainer_state.json saved & model reloadable
    final_best = save_artst_final_best(trainer, proc, tok, expected_ckpt)
    assert (final_best / "spm_char.model").read_bytes() == b"DUMMY_SPM_CHAR_MODEL_BYTES"
    assert (final_best / "preprocessor_config.json").exists()
    assert (final_best / "tokenizer_config.json").exists()
    assert (final_best / "trainer_state.json").exists()
    assert (final_best / "config.json").exists()

    reloaded = SpeechT5ForSpeechToText.from_pretrained(str(final_best))
    reloaded.eval()
    model.to("cpu").eval()
    x = torch.randn(1, 2000, dtype=torch.float32)
    m = torch.ones((1, 2000), dtype=torch.long)
    d = torch.tensor([[2, 10, 11]], dtype=torch.long)
    with torch.no_grad():
        diff = (
            model(input_values=x, attention_mask=m, decoder_input_ids=d).logits
            - reloaded(input_values=x, attention_mask=m, decoder_input_ids=d).logits
        ).abs().max().item()
    assert diff == 0.0

    # Runtime guards: reject test split and reject missing input_length
    with pytest.raises(ValueError, match="Disallowed dataset"):
        make_artst_trainer(
            cfg,
            run_name="artst_full",
            drive_root=tmp_path / "drive",
            results_root=tmp_path / "results",
            smoke=True,
            model=model,
            processor=proc,
            tokenizer=tok,
            train_dataset=train_ds,
            eval_dataset=bad_ds,
        )
    with pytest.raises(ValueError, match="input_length"):
        make_artst_trainer(
            cfg,
            run_name="artst_full",
            drive_root=tmp_path / "drive",
            results_root=tmp_path / "results",
            smoke=True,
            model=model,
            processor=proc,
            tokenizer=tok,
            train_dataset=missing_len_ds,
            eval_dataset=val_ds,
        )


def test_infer_artst_interface_attention_mask_and_max_length_assertion():
    # Exact 4-arg signature for transcribe_audio (REPO_STRUCTURE §4)
    sig = inspect.signature(infer_artst.transcribe_audio)
    assert list(sig.parameters.keys()) == [
        "audio_path_or_array",
        "sampling_rate",
        "decoding_mode",
        "num_beams",
    ]
    lt_sig = inspect.signature(infer_artst.load_transcriber)
    assert lt_sig.parameters["repetition_guard"].default is False

    seen_calls: list[dict] = []

    class _StubArTSTModel:
        dtype = torch.float32
        config = SimpleNamespace(max_text_positions=450)

        def generate(self, input_values, attention_mask, max_length, num_beams, num_return_sequences=1, **kw):
            assert attention_mask.dtype == torch.long
            seen_calls.append({"max_length": max_length, "num_beams": num_beams})
            return torch.ones((input_values.shape[0] * num_return_sequences, 4), dtype=torch.long)

    class _StubArTSTProc:
        def __call__(self, *, audio, sampling_rate, padding, return_attention_mask, return_tensors):
            assert padding is True
            assert return_attention_mask is True
            bsz = len(audio)
            return {
                "input_values": torch.zeros((bsz, 800), dtype=torch.float32),
                "attention_mask": torch.ones((bsz, 800), dtype=torch.int32),
            }

        def batch_decode(self, seqs, skip_special_tokens=True):
            return ["أحمد ذهب إلى المدرسة"] * len(seqs)

    # Exceeding max_text_positions must raise AssertionError
    with pytest.raises(AssertionError, match="max_text_positions"):
        ArTSTTranscriber(
            model=_StubArTSTModel(),  # type: ignore[arg-type]
            processor=_StubArTSTProc(),  # type: ignore[arg-type]
            model_name="artst_full",
            device=torch.device("cpu"),
            max_length_greedy=500,
        )

    transcriber = ArTSTTranscriber(
        model=_StubArTSTModel(),  # type: ignore[arg-type]
        processor=_StubArTSTProc(),  # type: ignore[arg-type]
        model_name="artst_full",
        device=torch.device("cpu"),
        max_length_greedy=450,
        max_length_beam=450,
        max_length_beam_paper=450,
    )

    out_b10 = transcriber.transcribe_batch(
        [np.zeros(1600, dtype=np.float32)], decoding_mode="beam_10"
    )[0]
    assert set(out_b10.keys()) == {"text", "normalized_text", "latency_sec", "model", "alternatives"}
    assert out_b10["normalized_text"] == "احمد ذهب الي المدرسة"
    assert seen_calls[-1] == {"max_length": 450, "num_beams": 10}

    prev = infer_artst._DEFAULT_TRANSCRIBER
    try:
        infer_artst.set_default_transcriber(transcriber)
        res_beam = infer_artst.transcribe_audio(np.zeros(1600, dtype=np.float32), 16000, "beam", 5)
        assert len(res_beam["alternatives"]) == 3
        res_greedy = infer_artst.transcribe_audio(np.zeros(1600, dtype=np.float32), 16000, "greedy", 5)
        assert res_greedy["alternatives"] == []
    finally:
        infer_artst._DEFAULT_TRANSCRIBER = prev

"""Unit tests for src/evaluation/metrics.py — covers all 18 cases in docs/PHASE2_PLAN.md (§3.2)."""

from __future__ import annotations

import random
import time
from types import SimpleNamespace

import jiwer
import numpy as np
import pytest
import yaml

from src.common.io_utils import make_prediction_record
from src.evaluation.metrics import (
    bootstrap_ci,
    build_hf_compute_metrics,
    compute_wer_cer,
    edit_counts_chars,
    edit_counts_words,
    paired_bootstrap,
    score_records,
    utterance_stats,
)


class _StubTokenizer:
    """Minimal CPU-only tokenizer stub that fails if -100 ever reaches batch_decode."""

    def __init__(self, vocab: dict[int, str], pad_token_id: int = 0) -> None:
        self.vocab = vocab
        self.pad_token_id = pad_token_id
        self.seen_ids: list[list[int]] = []

    def batch_decode(self, sequences, skip_special_tokens: bool = True) -> list[str]:
        out: list[str] = []
        for seq in sequences:
            row = [int(x) for x in seq]
            assert -100 not in row, f"-100 reached batch_decode: {row}"
            self.seen_ids.append(row)
            tokens = [
                self.vocab[i]
                for i in row
                if not (skip_special_tokens and i == self.pad_token_id) and i in self.vocab
            ]
            out.append(" ".join(tokens))
        return out


# Case 1: identical strings -> WER = CER = 0
def test_01_identical_strings():
    res = compute_wer_cer(["ذهب الولد الى المدرسة"], ["ذهب الولد الى المدرسة"])
    assert res.wer == 0.0
    assert res.cer == 0.0
    assert res.words.substitutions == 0
    assert res.words.deletions == 0
    assert res.words.insertions == 0
    assert res.words.hits == 4


# Case 2: one substituted word in 4-word Arabic ref -> S=1, WER=25.0
def test_02_single_substitution():
    ref = "ذهب الولد الى المدرسة"
    hyp = "ذهب الولد الى الجامعة"
    res = compute_wer_cer([ref], [hyp])
    assert res.words.substitutions == 1
    assert res.words.deletions == 0
    assert res.words.insertions == 0
    assert res.wer == pytest.approx(25.0)


# Case 3: one deleted word in 4-word ref -> D=1, WER=25.0
def test_03_single_deletion():
    ref = "ذهب الولد الى المدرسة"
    hyp = "ذهب الولد المدرسة"
    res = compute_wer_cer([ref], [hyp])
    assert res.words.deletions == 1
    assert res.words.substitutions == 0
    assert res.words.insertions == 0
    assert res.wer == pytest.approx(25.0)


# Case 4: 2-word ref, 4-word hyp (2 extra) -> I=2, WER=100.0
def test_04_two_insertions():
    ref = "ذهب الولد"
    hyp = "ذهب الولد الى المدرسة"
    res = compute_wer_cer([ref], [hyp])
    assert res.words.insertions == 2
    assert res.words.substitutions == 0
    assert res.words.deletions == 0
    assert res.wer == pytest.approx(100.0)


# Case 5: 1-word ref, 3 unrelated words -> S=1, I=2, WER=300.0 (WER > 100 allowed)
def test_05_wer_exceeds_100():
    res = compute_wer_cer(["كلمة"], ["واحد اثنان ثلاثة"])
    assert res.words.substitutions == 1
    assert res.words.insertions == 2
    assert res.words.deletions == 0
    assert res.wer == pytest.approx(300.0)


# Case 6: empty hyp vs 4-word ref -> D=4, WER=100.0
def test_06_empty_hypothesis():
    res = compute_wer_cer(["ذهب الولد الى المدرسة"], [""])
    assert res.words.deletions == 4
    assert res.words.substitutions == 0
    assert res.words.insertions == 0
    assert res.wer == pytest.approx(100.0)


# Case 7: empty reference skipped and counted in n_skipped_empty_ref, no exception
def test_07_empty_reference_skipped():
    res = compute_wer_cer(["", "   ", "ذهب الولد"], ["اي نص", "", "ذهب الولد"])
    assert res.n_skipped_empty_ref == 2
    assert res.n_utts == 1
    assert res.wer == 0.0
    assert res.cer == 0.0


# Case 8: corpus WER vs mean-of-utterances WER
def test_08_corpus_vs_mean_of_utterances():
    refs = ["a b", "c d e f g h i j"]
    hyps = ["a b", ""]
    res = compute_wer_cer(refs, hyps)
    # 8 deletions / 10 total ref words = 80.0% (NOT mean(0%, 100%) = 50.0%)
    assert res.wer == pytest.approx(80.0)


# Case 9: CER counts spaces ("ab cd" vs "ab ce" -> 1/5 = 20.0)
def test_09_cer_counts_spaces():
    res = compute_wer_cer(["ab cd"], ["ab ce"])
    assert res.chars.ref_len == 5
    assert res.chars.substitutions == 1
    assert res.cer == pytest.approx(20.0)


# Case 10: property test (200 random token strings) vs jiwer.wer to 1e-9
def test_10_property_test_against_jiwer():
    rng = random.Random(12345)
    vocab = ["ال", "كتاب", "جميل", "جدا", "في", "المدرسة", "اليوم", "مصر", "العربية", "نعم"]
    refs: list[str] = []
    hyps: list[str] = []
    for _ in range(200):
        ref_len = rng.randint(1, 12)
        hyp_len = rng.randint(0, 14)
        refs.append(" ".join(rng.choices(vocab, k=ref_len)))
        hyps.append(" ".join(rng.choices(vocab, k=hyp_len)))

    res = compute_wer_cer(refs, hyps)
    w = res.words
    assert w.substitutions + w.deletions + w.insertions == w.errors
    assert w.hits + w.substitutions + w.deletions == w.ref_len

    expected_wer = jiwer.wer(refs, hyps) * 100.0
    assert res.wer == pytest.approx(expected_wer, abs=1e-9)


# Case 11: normalize=True normalizes hamza/alef variants
def test_11_normalize_true():
    res = compute_wer_cer(["أحمد ذهب"], ["احمد ذهب"], normalize=True)
    assert res.wer == 0.0
    assert res.cer == 0.0


# Case 12: build_hf_compute_metrics replaces -100 before batch_decode and returns wer/cer in %
def test_12_build_hf_compute_metrics_masks_minus_100():
    tok = _StubTokenizer(vocab={1: "ذهب", 2: "الولد", 3: "المدرسة", 4: "الجامعة"}, pad_token_id=0)
    fn = build_hf_compute_metrics(tok)
    eval_pred = SimpleNamespace(
        predictions=np.array([[1, 2, -100], [1, 4, 0]]),
        label_ids=np.array([[1, 2, -100], [1, 3, -100]]),
    )
    out = fn(eval_pred)
    assert set(out.keys()) == {"wer", "cer"}
    # 4 ref words total, 1 substitution -> 25.0%
    assert out["wer"] == pytest.approx(25.0)
    assert out["cer"] > 0.0


# Case 13: bootstrap_ci deterministic, point inside CI; paired_bootstrap identical -> delta=0, brackets 0
def test_13_bootstrap_and_paired_bootstrap():
    refs = ["a b c d"] * 20
    hyps = ["a b c d"] * 10 + ["a b x d"] * 10
    stats = utterance_stats(refs, hyps)

    ci_1 = bootstrap_ci(stats, metric="wer", n_boot=500, seed=42)
    ci_2 = bootstrap_ci(stats, metric="wer", n_boot=500, seed=42)
    assert ci_1 == ci_2

    point = compute_wer_cer(refs, hyps).wer
    assert ci_1[0] <= point <= ci_1[1]

    paired = paired_bootstrap(stats, stats, n_boot=500, seed=42)
    assert paired["delta_wer"] == 0.0
    assert paired["ci_lo"] <= 0.0 <= paired["ci_hi"]


# Case 14: score_records raises when prediction_norm != normalize_fn(prediction_raw)
def test_14_score_records_raises_on_unnormalized_mismatch():
    bad_rec = make_prediction_record(
        sample_id="s1",
        dataset="cv18_test",
        dialect="MSA",
        reference_raw="أحمد ذهب",
        prediction_raw="أحمد ذهب",
        reference_norm="احمد ذهب",
        prediction_norm="أحمد ذهب",  # deliberately mismatched (hamza not normalized)
        decoding_mode="greedy",
        inference_time_sec=0.1,
        model_name="whisper_small_0h",
    )
    with pytest.raises(ValueError, match="Normalization mismatch"):
        score_records([bad_rec], verify_normalization=True)

    good_rec = dict(bad_rec, prediction_norm="احمد ذهب")
    res = score_records([good_rec], verify_normalization=True)
    assert res.wer == 0.0


# Case 15: fast CPU/no-network execution sanity check
def test_15_runs_fast_without_gpu_or_network():
    t0 = time.perf_counter()
    res = compute_wer_cer(["الذكاء الاصطناعي يغير العالم"] * 50, ["الذكاء الاصطناعي يغير العالم"] * 50)
    elapsed = time.perf_counter() - t0
    assert res.wer == 0.0
    assert elapsed < 2.0


# Case 16: empty-hyp fast path never invokes jiwer
def test_16_empty_hyp_fast_path_skips_jiwer(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("jiwer should not be invoked for empty hypothesis")

    monkeypatch.setattr(jiwer, "process_words", _boom)
    monkeypatch.setattr(jiwer, "process_characters", _boom)

    w_empty = edit_counts_words("a b c", "")
    assert (w_empty.substitutions, w_empty.deletions, w_empty.insertions, w_empty.hits) == (0, 3, 0, 0)

    w_ws = edit_counts_words("a b c", "   \t\n  ")
    assert (w_ws.substitutions, w_ws.deletions, w_ws.insertions, w_ws.hits) == (0, 3, 0, 0)

    c_empty = edit_counts_chars("ab cd", "")
    assert (c_empty.substitutions, c_empty.deletions, c_empty.insertions, c_empty.hits) == (0, 5, 0, 0)

    c_ws = edit_counts_chars("ab cd", "   ")
    assert (c_ws.substitutions, c_ws.deletions, c_ws.insertions, c_ws.hits) == (0, 5, 0, 0)


# Case 17: tuple predictions in build_hf_compute_metrics
def test_17_tuple_predictions_in_build_hf_compute_metrics():
    tok = _StubTokenizer(vocab={1: "مرحبا", 2: "بالعالم"}, pad_token_id=0)
    fn = build_hf_compute_metrics(tok)
    ids = np.array([[1, 2]])
    extra = np.zeros((1, 2, 4), dtype=np.float32)
    eval_pred = SimpleNamespace(predictions=(ids, extra), label_ids=np.array([[1, 2]]))
    out = fn(eval_pred)
    assert out["wer"] == 0.0
    assert out["cer"] == 0.0


# Case 18: normalizer binding from data_config.yaml (normalize_teh_marbuta: true changes score)
def test_18_normalizer_bound_to_data_config_yaml(tmp_path):
    tok = _StubTokenizer(vocab={1: "الجامعة", 2: "الجامعه"}, pad_token_id=0)
    eval_pred = SimpleNamespace(
        predictions=np.array([[2]]),
        label_ids=np.array([[1]]),
    )

    # Default locked config has normalize_teh_marbuta: false -> ة != ه -> WER = 100%
    fn_default = build_hf_compute_metrics(tok, data_config_path="configs/data_config.yaml")
    assert fn_default(eval_pred)["wer"] == pytest.approx(100.0)

    # Custom yaml with normalize_teh_marbuta: true -> ة == ه -> WER = 0%
    custom_cfg = {
        "text_normalization": {
            "remove_diacritics": True,
            "remove_tatweel": True,
            "normalize_alef": True,
            "normalize_alef_maksura": True,
            "normalize_teh_marbuta": True,
            "convert_eastern_digits": True,
            "remove_punctuation": True,
            "remove_latin": True,
            "min_chars_after_norm": 2,
        }
    }
    cfg_path = tmp_path / "custom_data_config.yaml"
    cfg_path.write_text(yaml.safe_dump(custom_cfg), encoding="utf-8")

    fn_custom = build_hf_compute_metrics(tok, data_config_path=cfg_path)
    assert fn_custom(eval_pred)["wer"] == pytest.approx(0.0)

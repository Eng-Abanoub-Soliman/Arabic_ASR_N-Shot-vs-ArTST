"""Fast CPU end-to-end synthetic test of the Wave 1 evaluation stack.

Covers: run_benchmark -> aggregate_results -> check_matrix -> write_error_report -> make_all_figures
plus Test-1 fairness actual manifest labels, seen/unseen breakdown, and sentence_overlap_report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.inference_utils import get_normalizer
from src.common.io_utils import save_json
from src.evaluation import (
    MODEL_REGISTRY,
    aggregate_results,
    benchmark_runner,
    check_matrix,
    fairness_breakdown_t1,
    load_predictions,
    make_all_figures,
    run_benchmark,
    seen_unseen_breakdown,
    sentence_overlap_report,
    write_error_report,
)


class _MockTranscriber:
    """Deterministic CPU-only Transcriber stub matching the §2.2 protocol."""

    def __init__(self, model_name: str, fixed_outputs: list[str]) -> None:
        self.model_name = model_name
        self.fixed_outputs = fixed_outputs
        self.normalizer = get_normalizer()
        self.calls: int = 0
        self._cursor: int = 0

    def reset_cursor(self) -> None:
        self._cursor = 0

    def transcribe_batch(
        self,
        arrays,
        sampling_rate: int = 16000,
        decoding_mode: str = "greedy",
        num_beams: int = 5,
        num_return_sequences: int = 1,
        return_confidence: bool = False,
        repetition_guard=None,
    ):
        self.calls += 1
        out = []
        for _ in arrays:
            text = self.fixed_outputs[self._cursor % len(self.fixed_outputs)]
            self._cursor += 1
            out.append(
                {
                    "text": text,
                    "normalized_text": self.normalizer(text),
                    "latency_sec": 0.04,
                    "model": self.model_name,
                    "alternatives": [],
                }
            )
        return out


class _FakeEvalDataset:
    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict:
        return self._rows[idx]

    def select(self, indices) -> _FakeEvalDataset:
        return _FakeEvalDataset([self._rows[i] for i in indices])


def test_evaluation_stack_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Take 24 real rows from cv18_test so fairness/seen_unseen joins test real manifest labels
    manifest_rows = pd.read_csv("results/manifests/cv18_test.csv").head(24)
    normalizer = get_normalizer()

    eval_rows: list[dict] = []
    mock_preds: list[str] = []
    for idx, row in manifest_rows.iterrows():
        ref_raw = str(row["reference_raw"])
        ref_norm = str(row["reference_norm"])
        # Make row 0 exceed 30s to test uniform 30s truncation accounting
        n_samples = 16000 * 32 if idx == 0 else 16000 * 2
        eval_rows.append(
            {
                "sample_id": str(row["sample_id"]),
                "dataset": "cv18_test",
                "dialect": str(row["dialect"]),
                "gender": str(row["gender"]),
                "age": str(row["age"]),
                "duration_sec": float(n_samples) / 16000.0,
                "audio": {"array": np.zeros(n_samples, dtype=np.float32), "sampling_rate": 16000},
                "reference_raw": ref_raw,
                "reference_norm": ref_norm,
            }
        )
        words = ref_norm.split()
        if idx % 8 == 0:
            mock_preds.append("")
        elif idx % 6 == 0 and len(words) >= 3:
            mock_preds.append(" ".join(words[:3] * 3))
        elif idx % 3 == 0 and len(words) >= 2:
            mock_preds.append(" ".join([words[0], "خطأ"] + words[2:]))
        else:
            mock_preds.append(ref_raw)

    fake_ds = _FakeEvalDataset(eval_rows)
    monkeypatch.setattr(benchmark_runner, "load_test_dataset", lambda *a, **kw: fake_ds)

    results_root = tmp_path / "results"
    preds_root = tmp_path / "predictions"

    transcriber = _MockTranscriber("whisper_small_0h", mock_preds)
    summaries = run_benchmark(
        "whisper_small_0h",
        ["test_1_cv18"],
        ["greedy", "beam_5"],
        batch_size=8,
        results_root=results_root,
        predictions_root=preds_root,
        n_boot=100,
        transcriber=transcriber,
    )
    assert len(summaries) == 2
    s_greedy = summaries[0]

    # Verify §2.4 JSON keys and 30s truncation count
    required_keys = {
        "model_name",
        "family",
        "train_hours",
        "test_key",
        "decoding_mode",
        "n_clips",
        "audio_hours",
        "wer",
        "cer",
        "sub",
        "del",
        "ins",
        "n_ref_words",
        "n_ref_chars",
        "wer_ci95",
        "cer_ci95",
        "n_empty_pred",
        "n_clips_truncated_30s",
        "mean_latency_sec_per_clip",
        "rtf",
        "batch_size",
        "dtype",
        "gpu",
        "checkpoint",
        "git_commit",
        "timestamp_utc",
        "per_dialect",
    }
    assert required_keys.issubset(s_greedy.keys())
    assert s_greedy["n_clips"] == 24
    assert s_greedy["n_clips_truncated_30s"] == 1
    assert s_greedy["n_empty_pred"] == 3

    # Verify resume=True skips already-completed cells without calling transcriber again
    prev_calls = transcriber.calls
    resumed = run_benchmark(
        "whisper_small_0h",
        ["test_1_cv18"],
        ["greedy", "beam_5"],
        results_root=results_root,
        predictions_root=preds_root,
        resume=True,
        transcriber=transcriber,
    )
    assert len(resumed) == 2
    assert transcriber.calls == prev_calls

    # Seed additional synthetic cells so aggregate_results, check_matrix, and make_all_figures
    # exercise Whisper N-shot + ArTST + Casablanca + latency + training curves
    for m_name, spec in MODEL_REGISTRY.items():
        for t_key, base_wer in (
            ("test_1_cv18", 28.0),
            ("test_2_fleurs", 38.0),
            ("test_3_mgb3", 58.0),
            ("test_4_casablanca", 64.0),
        ):
            out_json = results_root / spec.family / m_name / f"{t_key}__greedy.json"
            if out_json.exists():
                continue
            w_val = max(10.0, base_wer - 0.3 * spec.train_hours)
            cell = dict(s_greedy)
            cell.update(
                {
                    "model_name": m_name,
                    "family": spec.family,
                    "train_hours": spec.train_hours,
                    "test_key": t_key,
                    "decoding_mode": "greedy",
                    "wer": round(w_val, 2),
                    "cer": round(w_val * 0.45, 2),
                    "wer_ci95": [round(w_val - 1.5, 2), round(w_val + 1.5, 2)],
                    "per_dialect": (
                        {
                            "Egypt": {"n_clips": 12, "wer": w_val, "cer": w_val * 0.4},
                            "Morocco": {"n_clips": 12, "wer": w_val + 6.0, "cer": w_val * 0.5},
                        }
                        if t_key == "test_4_casablanca"
                        else {"MSA": {"n_clips": 24, "wer": w_val, "cer": w_val * 0.4}}
                    ),
                }
            )
            save_json(cell, out_json)

    # check_matrix: all 27 Tier-1 cells present; Tier 3 still has missing cells
    mat = check_matrix(results_root=results_root)
    t1 = mat.loc[mat["tier"] == "tier_1"]
    assert len(t1) == 27
    assert bool(t1["exists"].all())

    # aggregate_results
    agg_csv = results_root / "comparison" / "all_metrics.csv"
    agg_df = aggregate_results(results_root=results_root, out_csv=agg_csv)
    assert agg_csv.exists()
    assert len(agg_df) == 37  # 36 greedy (9x4) + 1 beam_5

    # write_error_report + fairness actual manifest labels + seen_unseen_breakdown
    pred_jsonl = preds_root / "whisper_small_0h" / "test_1_cv18__greedy.jsonl"
    err_files = write_error_report(
        pred_jsonl,
        tmp_path / "error_report",
        test_manifest_csv="results/manifests/cv18_test.csv",
        train_manifest_csv="results/manifests/cv18_train_full.csv",
        n_boot=100,
    )
    expected_err_artifacts = {
        "dialect_breakdown",
        "length_breakdown",
        "hallucination_report",
        "word_confusions",
        "char_confusions",
        "best_samples",
        "worst_samples",
        "fairness_gender",
        "fairness_age",
        "seen_unseen_breakdown",
    }
    assert expected_err_artifacts.issubset(err_files.keys())
    for p in err_files.values():
        assert p.exists()

    df_pred = load_predictions(pred_jsonl)
    assert all(normalizer(r) == n for r, n in zip(df_pred["reference_raw"], df_pred["reference_norm"]))

    fair = fairness_breakdown_t1(df_pred, "results/manifests/cv18_test.csv", n_boot=100)
    assert set(fair["gender"]["group"]).issubset({"male_masculine", "female_feminine", "unknown"})
    assert "n_speakers" in fair["gender"].columns

    seen_df = seen_unseen_breakdown(df_pred, n_boot=100)
    assert seen_df["group"].tolist() == ["seen", "unseen", "all"]

    # Add synthetic latency + training log so make_all_figures covers all 8 plots
    save_json(
        {
            "model_name": "whisper_small_full",
            "family": "whisper",
            "modes": {"greedy": {"mean_latency_sec": 0.21, "rtf": 0.05}},
        },
        results_root / "comparison" / "latency_whisper_small_full.json",
    )
    save_json(
        {
            "model_name": "artst_full",
            "family": "artst",
            "modes": {"greedy": {"mean_latency_sec": 0.14, "rtf": 0.03}},
        },
        results_root / "comparison" / "latency_artst_full.json",
    )
    log_csv = results_root / "whisper" / "whisper_small_full" / "log_history.csv"
    pd.DataFrame({"step": [50, 100, 150], "eval_wer": [40.0, 31.0, 33.0]}).to_csv(
        log_csv, index=False
    )

    figs = make_all_figures(
        all_metrics_csv=agg_csv,
        out_dir=results_root / "figures",
        results_root=results_root,
        fairness_dfs=fair,
    )
    assert len(figs) == 8
    for fig_path in figs.values():
        assert fig_path.exists() and fig_path.stat().st_size > 1000


def test_sentence_overlap_report_on_locked_manifests():
    rep = sentence_overlap_report(
        "results/manifests/cv18_train_full.csv",
        "results/manifests/cv18_test.csv",
    )
    assert rep["n_eval_sentences"] == 2484
    assert rep["n_overlapping"] == 385
    assert rep["pct_overlap"] == pytest.approx(15.4992, abs=1e-3)

"""Unit tests for Gate D1 figure fixes (F1-F6) in src/evaluation/plot_results.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.evaluation.plot_results import compute_error_composition_rates

EXPECTED_FIGURES: tuple[str, ...] = (
    "decoding_ablation_test1.png",
    "dialect_gap.png",
    "error_composition_test1.png",
    "fairness_t1.png",
    "latency_comparison.png",
    "model_comparison_bars.png",
    "nshot_curve_test1.png",
    "nshot_curve_test1_unseen.png",
    "training_curves.png",
)


def test_f1_error_composition_bars_match_wer_within_0_01():
    """F1 gate: every plotted Test-1 bar's S+D+I rate equals its WER within 0.01 (Whisper 0h = 40.86)."""
    df = pd.read_csv("results/comparison/all_metrics.csv")
    models = ["whisper_small_0h", "whisper_small_full", "artst_zeroshot", "artst_full"]
    comp = compute_error_composition_rates(
        df,
        models=models,
        test_key="test_1_cv18",
        decoding_mode="greedy",
        seen_unseen_csv="results/comparison/seen_unseen_t1.csv",
    )
    assert comp["model_name"].tolist() == models
    for _, row in comp.iterrows():
        assert row["total_rate"] == pytest.approx(row["wer"], abs=0.01), (
            f"Model {row['model_name']}: S+D+I={row['total_rate']:.4f} vs WER={row['wer']:.4f}"
        )
    w0 = comp.loc[comp["model_name"] == "whisper_small_0h"].iloc[0]
    assert w0["total_rate"] == pytest.approx(40.86, abs=0.01)


def test_d1_all_nine_figures_exist_and_are_wide_enough():
    fig_dir = Path("results/figures")
    for fname in EXPECTED_FIGURES:
        p = fig_dir / fname
        assert p.exists(), f"Missing figure: {p}"
        w, h = Image.open(p).size
        assert w >= 1200, f"Figure {fname} width {w} < 1200 px"
        assert h >= 600, f"Figure {fname} height {h} < 600 px"

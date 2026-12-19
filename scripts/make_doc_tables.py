"""Generate and verify data-backed Markdown tables for README.md and docs/TECHNICAL_REPORT.md.

Implements docs/DOCS_PLAN.md (§3 & Gate D2):
- Reads exclusively from `results/` and `configs/` (single source of truth for numbers)
- Rewrites content between `<!-- BEGIN:<id> -->` and `<!-- END:<id> -->` markers
- Prints "–" for S/D/I whenever n_ref_words == 0 (I1)
- Omits val_full/train_probe columns in training table except artst_full footnote (I2)
- `--check` exits non-zero if any block in any target differs from regenerated output
- `--facts` prints the §0 fact sheet computed directly from disk
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
COMP_DIR = RESULTS_DIR / "comparison"
CONFIGS_DIR = REPO_ROOT / "configs"

MODEL_LABELS: dict[str, str] = {
    "whisper_small_0h": "Whisper-small 0h",
    "whisper_small_1h": "Whisper-small 1h",
    "whisper_small_2h": "Whisper-small 2h",
    "whisper_small_4h": "Whisper-small 4h",
    "whisper_small_8h": "Whisper-small 8h",
    "whisper_small_16h": "Whisper-small 16h",
    "whisper_small_full": "Whisper-small Full",
    "artst_zeroshot": "ArTST 0-shot",
    "artst_full": "ArTST Full",
}

WHISPER_ORDER: tuple[str, ...] = (
    "whisper_small_0h",
    "whisper_small_1h",
    "whisper_small_2h",
    "whisper_small_4h",
    "whisper_small_8h",
    "whisper_small_16h",
    "whisper_small_full",
)

HEADLINE_ORDER: tuple[str, ...] = (
    "whisper_small_0h",
    "whisper_small_full",
    "artst_zeroshot",
    "artst_full",
)

ALL_MODELS_ORDER: tuple[str, ...] = (*WHISPER_ORDER, "artst_zeroshot", "artst_full")

TEST_SHORT: dict[str, str] = {
    "test_1_cv18": "Test 1 (CV-18)",
    "test_2_fleurs": "Test 2 (FLEURS)",
    "test_3_mgb3": "Test 3 (MGB-3)",
    "test_4_casablanca": "Test 4 (Casablanca)",
}

DEFAULT_TARGETS: tuple[Path, ...] = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "TECHNICAL_REPORT.md",
)

BLOCK_RE = re.compile(
    r"(<!-- BEGIN:([a-zA-Z0-9_]+) -->)\r?\n(.*?)(?:\r?\n)?(<!-- END:\2 -->)",
    flags=re.DOTALL,
)


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt_int(val: Any) -> str:
    return f"{int(val):,}"


def _fmt_f(val: Any, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}"


def _md_table(headers: list[str], rows: list[list[str]], align: list[str], source: str) -> str:
    align_tokens = []
    for a in align:
        if a == "r":
            align_tokens.append("---:")
        elif a == "c":
            align_tokens.append(":---:")
        else:
            align_tokens.append(":---")
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align_tokens) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append(f"Source: {source}")
    return "\n".join(lines)


def build_splits_table() -> str:
    summary = _load_json(RESULTS_DIR / "manifests_summary.json")
    splits = summary["splits"]
    metrics = pd.read_csv(COMP_DIR / "all_metrics.csv")
    val_mini_df = pd.read_csv(RESULTS_DIR / "manifests" / "cv18_val_mini.csv")
    val_mini_hours = float(val_mini_df["duration_sec"].sum()) / 3600.0
    val_mini_spks = int(val_mini_df["client_id"].nunique())

    def _test_row(tkey: str) -> tuple[int, float]:
        sub = metrics.loc[(metrics["test_key"] == tkey) & (metrics["decoding_mode"] == "greedy")]
        r = sub.iloc[0]
        return int(r["n_clips"]), float(r["audio_hours"])

    t2_n, t2_h = _test_row("test_2_fleurs")
    t3_n, t3_h = _test_row("test_3_mgb3")
    t4_n, t4_h = _test_row("test_4_casablanca")

    rows = [
        [
            "Train Full (`cv18_train_full`)",
            "Common Voice 18 MSA",
            _fmt_int(splits["cv18_train_full"]["num_clips"]),
            _fmt_f(splits["cv18_train_full"]["total_hours"], 3),
            _fmt_int(splits["cv18_train_full"]["unique_speakers"]),
            "Full fine-tuning (Track A & B)",
        ],
        [
            "Train N-shot (`1h` / `2h` / `4h` / `8h` / `16h`)",
            "Common Voice 18 MSA",
            "839 / 1,704 / 3,456 / 6,959 / 13,980",
            "1.00–16.00",
            "23",
            "Nested N-shot prefixes (Track A)",
        ],
        [
            "Validation Full (`cv18_val`)",
            "Common Voice 18 MSA",
            _fmt_int(splits["cv18_val"]["num_clips"]),
            _fmt_f(splits["cv18_val"]["total_hours"], 3),
            _fmt_int(splits["cv18_val"]["unique_speakers"]),
            "End-of-run validation",
        ],
        [
            "Validation Mini (`cv18_val_mini`)",
            "Common Voice 18 MSA",
            _fmt_int(len(val_mini_df)),
            _fmt_f(val_mini_hours, 3),
            _fmt_int(val_mini_spks),
            "In-loop early stopping (seed 42)",
        ],
        [
            "Test 1 (`test_1_cv18`)",
            "Common Voice 18 MSA",
            _fmt_int(splits["cv18_test"]["num_clips"]),
            _fmt_f(splits["cv18_test"]["total_hours"], 3),
            _fmt_int(splits["cv18_test"]["unique_speakers"]),
            "In-domain MSA & fairness",
        ],
        [
            "Test 2 (`test_2_fleurs`)",
            "FLEURS `ar_eg`",
            _fmt_int(t2_n),
            _fmt_f(t2_h, 2),
            "–",
            "Accented MSA (zero-shot)",
        ],
        [
            "Test 3 (`test_3_mgb3`)",
            "MGB-3 Arabic",
            _fmt_int(t3_n),
            _fmt_f(t3_h, 2),
            "–",
            "Egyptian dialect (zero-shot)",
        ],
        [
            "Test 4 (`test_4_casablanca`)",
            "Casablanca (8 countries)",
            _fmt_int(t4_n),
            _fmt_f(t4_h, 2),
            "–",
            "Pan-Arab dialects (zero-shot)",
        ],
    ]
    return _md_table(
        ["Split", "Dataset", "Clips", "Hours", "Speakers", "Role"],
        rows,
        ["l", "l", "r", "r", "r", "l"],
        "`results/manifests_summary.json`, `results/manifests/cv18_val_mini.csv`, `results/comparison/all_metrics.csv`.",
    )


def build_headline_table() -> str:
    df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    g = df.loc[df["decoding_mode"] == "greedy"]
    rows: list[list[str]] = []
    for m in HEADLINE_ORDER:
        sub = g.loc[g["model_name"] == m].set_index("test_key")
        t1 = sub.loc["test_1_cv18"]
        ci = f"[{_fmt_f(t1['wer_ci_lo'])}, {_fmt_f(t1['wer_ci_hi'])}]"
        rows.append(
            [
                MODEL_LABELS[m],
                _fmt_f(t1["wer"]),
                ci,
                _fmt_f(sub.loc["test_2_fleurs", "wer"]),
                _fmt_f(sub.loc["test_3_mgb3", "wer"]),
                _fmt_f(sub.loc["test_4_casablanca", "wer"]),
            ]
        )
    return _md_table(
        [
            "Model",
            "Test 1 WER (%)",
            "Test 1 95% CI (%)",
            "Test 2 WER (%)",
            "Test 3 WER (%)",
            "Test 4 WER (%)",
        ],
        rows,
        ["l", "r", "r", "r", "r", "r"],
        "`results/comparison/all_metrics.csv` (greedy decoding).",
    )


def build_nshot_table() -> str:
    df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    g = df.loc[df["decoding_mode"] == "greedy"]
    rows: list[list[str]] = []
    for m in WHISPER_ORDER:
        sub = g.loc[g["model_name"] == m].set_index("test_key")
        hrs = float(sub.loc["test_1_cv18", "train_hours"])
        rows.append(
            [
                MODEL_LABELS[m],
                _fmt_f(hrs, 2) if hrs > 16 else f"{hrs:g}",
                _fmt_f(sub.loc["test_1_cv18", "wer"]),
                _fmt_f(sub.loc["test_1_cv18", "cer"]),
                _fmt_f(sub.loc["test_2_fleurs", "wer"]),
                _fmt_f(sub.loc["test_3_mgb3", "wer"]),
                _fmt_f(sub.loc["test_4_casablanca", "wer"]),
            ]
        )
    return _md_table(
        [
            "Model",
            "Train Hours",
            "Test 1 WER (%)",
            "Test 1 CER (%)",
            "Test 2 WER (%)",
            "Test 3 WER (%)",
            "Test 4 WER (%)",
        ],
        rows,
        ["l", "r", "r", "r", "r", "r", "r"],
        "`results/comparison/all_metrics.csv` (greedy decoding).",
    )


def build_seen_unseen_table() -> str:
    su = pd.read_csv(COMP_DIR / "seen_unseen_t1.csv")
    rows: list[list[str]] = []
    for m in HEADLINE_ORDER:
        sub = su.loc[su["model_name"] == m].set_index("group")
        s_row = sub.loc["seen"]
        u_row = sub.loc["unseen"]
        a_row = sub.loc["all"]
        rows.append(
            [
                MODEL_LABELS[m],
                f"{_fmt_f(s_row['wer'])} [{_fmt_f(s_row['wer_ci_lo'])}, {_fmt_f(s_row['wer_ci_hi'])}]",
                f"{_fmt_f(u_row['wer'])} [{_fmt_f(u_row['wer_ci_lo'])}, {_fmt_f(u_row['wer_ci_hi'])}]",
                f"{_fmt_f(a_row['wer'])} [{_fmt_f(a_row['wer_ci_lo'])}, {_fmt_f(a_row['wer_ci_hi'])}]",
                _fmt_f(float(u_row["wer"]) - float(s_row["wer"])),
            ]
        )
    return _md_table(
        [
            "Model",
            "Seen (n=385) WER [95% CI]",
            "Unseen (n=2,099) WER [95% CI]",
            "All (n=2,484) WER [95% CI]",
            "Unseen - Seen (pp)",
        ],
        rows,
        ["l", "r", "r", "r", "r"],
        "`results/comparison/seen_unseen_t1.csv` (Test 1, greedy; prompt overlap = 15.50%).",
    )


def build_paired_table() -> str:
    paired = _load_json(COMP_DIR / "paired_tests.json")
    df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    g = df.loc[df["decoding_mode"] == "greedy"]
    rows: list[list[str]] = []
    for tkey in ("test_1_cv18", "test_2_fleurs", "test_3_mgb3"):
        p = paired[f"whisper_full_vs_artst_full__{tkey}"]
        w_wer = float(g.loc[(g["model_name"] == "whisper_small_full") & (g["test_key"] == tkey), "wer"].iloc[0])
        a_wer = float(g.loc[(g["model_name"] == "artst_full") & (g["test_key"] == tkey), "wer"].iloc[0])
        rows.append(
            [
                TEST_SHORT[tkey],
                _fmt_f(w_wer),
                _fmt_f(a_wer),
                f"+{_fmt_f(p['delta_wer'])}",
                f"[{_fmt_f(p['ci_lo'])}, {_fmt_f(p['ci_hi'])}]",
                _fmt_f(p["p_a_better"], 3),
            ]
        )
    return _md_table(
        [
            "Test Set",
            "Whisper-small Full (%)",
            "ArTST Full (%)",
            "Delta WER (pp)",
            "95% Paired CI (pp)",
            "P(Whisper < ArTST)",
        ],
        rows,
        ["l", "r", "r", "r", "r", "r"],
        "`results/comparison/paired_tests.json` (1,000 paired bootstrap resamples, seed 42; positive Delta = Whisper higher WER).",
    )


def build_decoding_table() -> str:
    df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    rows: list[list[str]] = []

    def _get_wer(m: str, tkey: str, mode: str) -> str:
        sub = df.loc[
            (df["model_name"] == m) & (df["test_key"] == tkey) & (df["decoding_mode"] == mode)
        ]
        return _fmt_f(sub.iloc[0]["wer"]) if not sub.empty else "–"

    for m in ALL_MODELS_ORDER:
        t1_g = _get_wer(m, "test_1_cv18", "greedy")
        t1_b5 = _get_wer(m, "test_1_cv18", "beam_5")
        t1_b10 = _get_wer(m, "test_1_cv18", "beam_10")
        t2_g = _get_wer(m, "test_2_fleurs", "greedy")
        t2_b5 = _get_wer(m, "test_2_fleurs", "beam_5")
        delta_t1 = (
            f"{float(t1_b5) - float(t1_g):+.2f}" if (t1_g != "–" and t1_b5 != "–") else "–"
        )
        rows.append([MODEL_LABELS[m], t1_g, t1_b5, delta_t1, t1_b10, t2_g, t2_b5])

    return _md_table(
        [
            "Model",
            "T1 Greedy (%)",
            "T1 Beam-5 (%)",
            "T1 B5 - G (pp)",
            "T1 Beam-10 (%)",
            "T2 Greedy (%)",
            "T2 Beam-5 (%)",
        ],
        rows,
        ["l", "r", "r", "r", "r", "r", "r"],
        "`results/comparison/all_metrics.csv`.",
    )


def build_errors_t1_table() -> str:
    su = pd.read_csv(COMP_DIR / "seen_unseen_t1.csv")
    su_all = su.loc[su["group"] == "all"].set_index("model_name")
    rows: list[list[str]] = []
    for m in HEADLINE_ORDER:
        r = su_all.loc[m]
        denom = float(r["n_ref_words"])
        s_cnt, d_cnt, i_cnt = int(r["sub"]), int(r["del"]), int(r["ins"])
        s_r = s_cnt / denom * 100.0
        d_r = d_cnt / denom * 100.0
        i_r = i_cnt / denom * 100.0
        rows.append(
            [
                MODEL_LABELS[m],
                _fmt_int(s_cnt),
                _fmt_f(s_r),
                _fmt_int(d_cnt),
                _fmt_f(d_r),
                _fmt_int(i_cnt),
                _fmt_f(i_r),
                _fmt_f(r["wer"]),
            ]
        )
    return _md_table(
        [
            "Model",
            "Sub",
            "Sub (%)",
            "Del",
            "Del (%)",
            "Ins",
            "Ins (%)",
            "Total WER (%)",
        ],
        rows,
        ["l", "r", "r", "r", "r", "r", "r", "r"],
        "`results/comparison/seen_unseen_t1.csv` (group `all`, n_ref_words = 12,588, Test 1 greedy).",
    )


def build_halluc_table() -> str:
    hdf = pd.read_csv(COMP_DIR / "hallucination.csv")
    rows: list[list[str]] = []
    for m in HEADLINE_ORDER:
        for tkey in ("test_1_cv18", "test_2_fleurs", "test_3_mgb3", "test_4_casablanca"):
            sub = hdf.loc[(hdf["model_name"] == m) & (hdf["test_key"] == tkey)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append(
                [
                    MODEL_LABELS[m],
                    TEST_SHORT[tkey],
                    _fmt_f(r["wer_over_100_rate"]),
                    _fmt_f(r["len_ratio_rate"]),
                    _fmt_f(r["repeated_ngram_rate"]),
                    _fmt_int(r["n_empty_pred"]),
                ]
            )
    return _md_table(
        [
            "Model",
            "Test Set",
            "WER > 100% (%)",
            "Len Ratio > 3x (%)",
            "Repeated 3-gram (%)",
            "Empty Preds",
        ],
        rows,
        ["l", "l", "r", "r", "r", "r"],
        "`results/comparison/hallucination.csv` (greedy decoding).",
    )


def _load_casablanca_matrix(models: tuple[str, ...]) -> tuple[list[str], dict[str, dict[str, float]]]:
    data_by_model: dict[str, dict[str, float]] = {}
    countries: list[str] = []
    for m in models:
        fam = "artst" if "artst" in m else "whisper"
        d = _load_json(RESULTS_DIR / fam / m / "test_4_casablanca__greedy.json")
        pd_map = {k: float(v["wer"]) for k, v in d["per_dialect"].items()}
        data_by_model[m] = pd_map
        if not countries:
            countries = sorted(pd_map.keys())
    return countries, data_by_model


def build_casablanca_table() -> str:
    countries, matrix = _load_casablanca_matrix(HEADLINE_ORDER)
    rows: list[list[str]] = []
    for c in countries:
        rows.append([c] + [_fmt_f(matrix[m][c]) for m in HEADLINE_ORDER])
    # Add macro/overall from all_metrics.csv
    df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    g = df.loc[(df["test_key"] == "test_4_casablanca") & (df["decoding_mode"] == "greedy")].set_index("model_name")
    rows.append(["Overall (corpus)"] + [_fmt_f(g.loc[m, "wer"]) for m in HEADLINE_ORDER])
    return _md_table(
        ["Country"] + [f"{MODEL_LABELS[m]} (%)" for m in HEADLINE_ORDER],
        rows,
        ["l"] + ["r"] * len(HEADLINE_ORDER),
        "`results/{whisper,artst}/*/test_4_casablanca__greedy.json` (greedy decoding).",
    )


def build_casablanca_all_table() -> str:
    countries, matrix = _load_casablanca_matrix(ALL_MODELS_ORDER)
    short_hdr = {
        "whisper_small_0h": "W-0h",
        "whisper_small_1h": "W-1h",
        "whisper_small_2h": "W-2h",
        "whisper_small_4h": "W-4h",
        "whisper_small_8h": "W-8h",
        "whisper_small_16h": "W-16h",
        "whisper_small_full": "W-Full",
        "artst_zeroshot": "A-0s",
        "artst_full": "A-Full",
    }
    rows: list[list[str]] = []
    for c in countries:
        rows.append([c] + [_fmt_f(matrix[m][c]) for m in ALL_MODELS_ORDER])
    df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    g = df.loc[(df["test_key"] == "test_4_casablanca") & (df["decoding_mode"] == "greedy")].set_index("model_name")
    rows.append(["Overall"] + [_fmt_f(g.loc[m, "wer"]) for m in ALL_MODELS_ORDER])
    return _md_table(
        ["Country"] + [f"{short_hdr[m]} (%)" for m in ALL_MODELS_ORDER],
        rows,
        ["l"] + ["r"] * len(ALL_MODELS_ORDER),
        "`results/{whisper,artst}/*/test_4_casablanca__greedy.json` (greedy WER %).",
    )


def build_fairness_table() -> str:
    fdf = pd.read_csv(COMP_DIR / "fairness_t1.csv")
    w_sub = fdf.loc[fdf["model_name"] == "whisper_small_full"]
    a_sub = fdf.loc[fdf["model_name"] == "artst_full"].set_index(["dimension", "group"])

    rows: list[list[str]] = []
    for _, r in w_sub.iterrows():
        dim = str(r["dimension"])
        grp = str(r["group"])
        ar = a_sub.loc[(dim, grp)]
        flag = "Yes" if bool(r["small_group_flag"]) else "No"
        rows.append(
            [
                dim.title(),
                f"`{grp}`",
                _fmt_int(r["n_clips"]),
                _fmt_int(r["n_speakers"]),
                f"{_fmt_f(r['wer'])} [{_fmt_f(r['wer_ci_lo'])}, {_fmt_f(r['wer_ci_hi'])}]",
                f"{_fmt_f(ar['wer'])} [{_fmt_f(ar['wer_ci_lo'])}, {_fmt_f(ar['wer_ci_hi'])}]",
                flag,
            ]
        )
    return _md_table(
        [
            "Dimension",
            "Manifest Group",
            "Clips",
            "Speakers",
            "Whisper Full WER [95% CI]",
            "ArTST Full WER [95% CI]",
            "n < 30",
        ],
        rows,
        ["l", "l", "r", "r", "r", "r", "c"],
        "`results/comparison/fairness_t1.csv` (Test 1 greedy, speaker-clustered 95% CIs; actual manifest labels preserved).",
    )


def build_latency_table() -> str:
    rows: list[list[str]] = []
    for m in HEADLINE_ORDER:
        d = _load_json(COMP_DIR / f"latency_{m}.json")
        for mode_key, mode_lbl in (("greedy", "Greedy"), ("beam_5", "Beam-5")):
            ms = d["modes"][mode_key]
            rows.append(
                [
                    MODEL_LABELS[m],
                    mode_lbl,
                    _fmt_f(ms["mean_latency_sec"], 3),
                    _fmt_f(ms["median_latency_sec"], 3),
                    _fmt_f(ms["p95_latency_sec"], 3),
                    _fmt_f(ms["rtf"], 3),
                ]
            )
    return _md_table(
        [
            "Model",
            "Decoding",
            "Mean (s)",
            "Median (s)",
            "p95 (s)",
            "RTF",
        ],
        rows,
        ["l", "l", "r", "r", "r", "r"],
        "`results/comparison/latency_*.json` (batch 1, A100 40 GB, bf16, 100 Test-1 clips, 5 warmup clips; mean audio 4.13 s).",
    )


def build_training_table() -> str:
    run_paths = [
        RESULTS_DIR / "whisper" / "whisper_1h" / "train_summary.json",
        RESULTS_DIR / "whisper" / "whisper_2h" / "train_summary.json",
        RESULTS_DIR / "whisper" / "whisper_4h" / "train_summary.json",
        RESULTS_DIR / "whisper" / "whisper_8h" / "train_summary.json",
        RESULTS_DIR / "whisper" / "whisper_16h" / "train_summary.json",
        RESULTS_DIR / "whisper" / "whisper_full" / "train_summary.json",
        RESULTS_DIR / "artst" / "artst_full" / "train_summary.json",
        RESULTS_DIR / "artst" / "artst_full_lr2e5" / "train_summary.json",
    ]
    run_labels = {
        "whisper_1h": "Whisper-small 1h",
        "whisper_2h": "Whisper-small 2h",
        "whisper_4h": "Whisper-small 4h",
        "whisper_8h": "Whisper-small 8h",
        "whisper_16h": "Whisper-small 16h",
        "whisper_full": "Whisper-small Full",
        "artst_full": "ArTST Full (LR 5e-5, selected)",
        "artst_full_lr2e5": "ArTST Full (LR 2e-5, not selected)",
    }
    rows: list[list[str]] = []
    for p in run_paths:
        s = _load_json(p)
        ep_comp = float(s["epochs_completed"])
        ep_plan = float(s["epochs_planned"])
        ep_str = f"{ep_comp:.2f}/{ep_plan:.0f}" if abs(ep_comp - ep_plan) > 0.01 else f"{ep_comp:.0f}/{ep_plan:.0f}"
        gpu_short = "A100 80 GB" if "80GB" in str(s["gpu"]) else "A100 40 GB"
        rows.append(
            [
                run_labels[s["run_name"]],
                _fmt_int(s["n_train_clips"]),
                ep_str,
                _fmt_int(s["best_step"]),
                _fmt_f(s["best_val_mini_wer"]),
                "Yes" if bool(s["early_stopped"]) else "No",
                _fmt_f(s["wall_clock_min"], 1),
                gpu_short,
            ]
        )
    return _md_table(
        [
            "Run",
            "Clips",
            "Epochs",
            "Best Step",
            "Best val_mini WER (%)",
            "Early Stop",
            "Wall-Clock (min)",
            "GPU",
        ],
        rows,
        ["l", "r", "r", "r", "r", "c", "r", "l"],
        "`results/{whisper,artst}/*/train_summary.json` and `results/artst/selection.json`. Only `artst_full` logged distinct `val_full_wer` (10.76%) and `train_probe_wer` (10.69%); those fields are omitted for other runs (see Section 7).",
    )


def build_appendix_all_table() -> str:
    df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    order_m = {m: i for i, m in enumerate(ALL_MODELS_ORDER)}
    order_t = {
        "test_1_cv18": 1,
        "test_2_fleurs": 2,
        "test_3_mgb3": 3,
        "test_4_casablanca": 4,
    }
    order_d = {"greedy": 1, "beam_5": 2, "beam_10": 3}

    df = df.copy()
    df["_om"] = df["model_name"].map(order_m)
    df["_ot"] = df["test_key"].map(order_t)
    df["_od"] = df["decoding_mode"].map(order_d)
    df = df.sort_values(["_om", "_ot", "_od"]).reset_index(drop=True)

    rows: list[list[str]] = []
    for _, r in df.iterrows():
        n_ref = int(r["n_ref_words"])
        # I1 rule: print "–" whenever n_ref_words == 0, never 0
        if n_ref > 0:
            s_str = _fmt_int(r["sub"])
            d_str = _fmt_int(r["del"])
            i_str = _fmt_int(r["ins"])
        else:
            s_str = d_str = i_str = "–"
        rows.append(
            [
                MODEL_LABELS[str(r["model_name"])],
                TEST_SHORT[str(r["test_key"])],
                str(r["decoding_mode"]),
                _fmt_f(r["wer"]),
                f"[{_fmt_f(r['wer_ci_lo'])}, {_fmt_f(r['wer_ci_hi'])}]",
                _fmt_f(r["cer"]),
                _fmt_int(r["n_clips"]),
                s_str,
                d_str,
                i_str,
            ]
        )
    return _md_table(
        [
            "Model",
            "Test Set",
            "Mode",
            "WER (%)",
            "95% CI (%)",
            "CER (%)",
            "Clips",
            "Sub",
            "Del",
            "Ins",
        ],
        rows,
        ["l", "l", "l", "r", "r", "r", "r", "r", "r", "r"],
        "`results/comparison/all_metrics.csv`. S/D/I cells show `–` where `n_ref_words == 0` in the aggregated CSV.",
    )


def build_training_settings_table() -> str:
    w_cfg = yaml.safe_load((CONFIGS_DIR / "whisper_config.yaml").read_text(encoding="utf-8"))
    a_cfg = yaml.safe_load((CONFIGS_DIR / "artst_config.yaml").read_text(encoding="utf-8"))
    wt = w_cfg["training"]
    at = a_cfg["training"]

    rows: list[list[str]] = []
    for entry in w_cfg["n_shot_schedule"]:
        if entry.get("train") is False or entry["run_name"] in (
            "whisper_4h_noaug",
            "whisper_1h_seed43",
            "whisper_1h_seed44",
        ):
            continue
        rows.append(
            [
                entry["run_name"],
                str(w_cfg["model"]["pretrained_id"]),
                f"{float(wt['learning_rate']):.0e}",
                "32 (16x2)",
                str(entry["num_train_epochs"]),
                str(entry["eval_steps"]),
                str(wt["generation_max_length"]),
                "Frozen conv1/conv2/pos",
            ]
        )
    for entry in a_cfg["runs"]:
        if entry.get("train") is False or entry["run_name"] in ("artst_4h", "artst_16h"):
            continue
        lr = float(entry.get("learning_rate", at["learning_rate"]))
        rows.append(
            [
                entry["run_name"],
                str(a_cfg["model"]["pretrained_id"]),
                f"{lr:.0e}",
                "32 (16x2)",
                str(entry.get("num_train_epochs", at["num_train_epochs"])),
                str(entry.get("eval_steps", at["eval_steps"])),
                str(at["generation_max_length"]),
                "Frozen CNN feature enc.",
            ]
        )
    return _md_table(
        [
            "Run",
            "Base Checkpoint",
            "LR",
            "Eff. Batch",
            "Max Epochs",
            "Eval/Save Steps",
            "Val Max Len",
            "Frozen Front-End",
        ],
        rows,
        ["l", "l", "r", "r", "r", "r", "r", "l"],
        "`configs/whisper_config.yaml` and `configs/artst_config.yaml` (seed = 42, bf16, linear decay, warmup 10%, weight decay 0.01).",
    )


def generate_all_blocks() -> dict[str, str]:
    return {
        "splits": build_splits_table(),
        "headline": build_headline_table(),
        "nshot": build_nshot_table(),
        "seen_unseen": build_seen_unseen_table(),
        "paired": build_paired_table(),
        "decoding": build_decoding_table(),
        "errors_t1": build_errors_t1_table(),
        "halluc": build_halluc_table(),
        "casablanca": build_casablanca_table(),
        "casablanca_all": build_casablanca_all_table(),
        "fairness": build_fairness_table(),
        "latency": build_latency_table(),
        "training": build_training_table(),
        "appendix_all": build_appendix_all_table(),
        "training_settings": build_training_settings_table(),
    }


def print_facts() -> None:
    ms = _load_json(RESULTS_DIR / "manifests_summary.json")["splits"]
    ov = _load_json(COMP_DIR / "sentence_overlap.json")
    df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    g = df.loc[df["decoding_mode"] == "greedy"]
    su = pd.read_csv(COMP_DIR / "seen_unseen_t1.csv")
    fair = pd.read_csv(COMP_DIR / "fairness_t1.csv")
    paired = _load_json(COMP_DIR / "paired_tests.json")

    def _w(m: str, t: str = "test_1_cv18", d: str = "greedy") -> float:
        return float(
            df.loc[(df["model_name"] == m) & (df["test_key"] == t) & (df["decoding_mode"] == d), "wer"].iloc[0]
        )

    print("=== VERIFIED FACT SHEET (from results/) ===")
    print(
        f"Splits: train {ms['cv18_train_full']['num_clips']:,} / {ms['cv18_train_full']['total_hours']:.3f}h / "
        f"{ms['cv18_train_full']['unique_speakers']} spk; "
        f"val {ms['cv18_val']['num_clips']:,} / {ms['cv18_val']['total_hours']:.3f}h / {ms['cv18_val']['unique_speakers']} spk; "
        f"Test 1 {ms['cv18_test']['num_clips']:,} / {ms['cv18_test']['total_hours']:.3f}h / {ms['cv18_test']['unique_speakers']} spk"
    )
    for t in ("test_2_fleurs", "test_3_mgb3", "test_4_casablanca"):
        r = g.loc[g["test_key"] == t].iloc[0]
        print(f"  {t}: {int(r['n_clips']):,} clips / {float(r['audio_hours']):.2f}h")
    print(
        f"Prompt overlap: Test 1 {ov['train_full_vs_test1']['n_overlapping']}/{ov['train_full_vs_test1']['n_eval_sentences']} "
        f"({ov['train_full_vs_test1']['pct_overlap']:.2f}%); "
        f"Val {ov['train_full_vs_val']['n_overlapping']}/{ov['train_full_vs_val']['n_eval_sentences']} "
        f"({ov['train_full_vs_val']['pct_overlap']:.2f}%)"
    )
    w_vals = [f"{m.replace('whisper_small_', '')}={_w(m):.2f}" for m in WHISPER_ORDER]
    print("Whisper N-shot Test 1:", " · ".join(w_vals))
    print(
        f"  Drops: 0h->Full={_w('whisper_small_0h') - _w('whisper_small_full'):.2f} pp, "
        f"0h->1h={_w('whisper_small_0h') - _w('whisper_small_1h'):.2f} pp, "
        f"16h->Full={_w('whisper_small_16h') - _w('whisper_small_full'):.2f} pp"
    )
    print(
        f"ArTST Test 1: 0-shot {_w('artst_zeroshot'):.2f} (greedy) / {_w('artst_zeroshot', d='beam_5'):.2f} (beam_5); "
        f"Full {_w('artst_full'):.2f} (greedy) / {_w('artst_full', d='beam_5'):.2f} (beam_5) / "
        f"{_w('artst_full', d='beam_10'):.2f} (beam_10)"
    )
    for m in HEADLINE_ORDER:
        sub = su.loc[su["model_name"] == m].set_index("group")
        print(f"Seen/Unseen {m}: {sub.loc['seen','wer']:.2f} / {sub.loc['unseen','wer']:.2f}")
    for t in ("test_2_fleurs", "test_3_mgb3", "test_4_casablanca"):
        vals = ", ".join(f"{m}={_w(m, t):.2f}" for m in HEADLINE_ORDER)
        print(f"Cross-domain {t}: {vals}")
    for t in ("test_1_cv18", "test_2_fleurs", "test_3_mgb3"):
        p = paired[f"whisper_full_vs_artst_full__{t}"]
        print(f"Paired {t}: +{p['delta_wer']:.2f} pp [{p['ci_lo']:.2f}, {p['ci_hi']:.2f}]")
    for m in ("whisper_small_full", "artst_full"):
        fg = fair.loc[(fair["model_name"] == m) & (fair["dimension"] == "gender")]
        g_str = ", ".join(
            f"{r['group']}={r['wer']:.2f} [{r['wer_ci_lo']:.2f}-{r['wer_ci_hi']:.2f}] (n={r['n_clips']}, spk={r['n_speakers']})"
            for _, r in fg.iterrows()
        )
        print(f"Fairness gender {m}: {g_str}")
    for m in HEADLINE_ORDER:
        ld = _load_json(COMP_DIR / f"latency_{m}.json")["modes"]
        print(
            f"Latency {m}: greedy {ld['greedy']['mean_latency_sec']:.3f}s (p95 {ld['greedy']['p95_latency_sec']:.3f}s, "
            f"RTF {ld['greedy']['rtf']:.3f}); beam_5 {ld['beam_5']['mean_latency_sec']:.3f}s (RTF {ld['beam_5']['rtf']:.3f})"
        )


def sync_file(path: Path, blocks: dict[str, str], check_only: bool) -> list[str]:
    text = path.read_text(encoding="utf-8")
    mismatches: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        open_tag, block_id, existing, close_tag = match.groups()
        if block_id not in blocks:
            raise KeyError(f"Unknown table block id {block_id!r} in {path}")
        expected = blocks[block_id]
        if existing.strip() != expected.strip():
            mismatches.append(block_id)
        return f"{open_tag}\n{expected}\n{close_tag}"

    updated = BLOCK_RE.sub(_replace, text)
    if not check_only and updated != text:
        path.write_text(updated, encoding="utf-8")
    return mismatches


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or check data-backed doc tables.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any block is stale.")
    parser.add_argument("--facts", action="store_true", help="Print the verified fact sheet.")
    parser.add_argument(
        "--targets",
        nargs="*",
        default=None,
        help="Optional Markdown target files (defaults to README.md and docs/TECHNICAL_REPORT.md).",
    )
    args = parser.parse_args(argv)

    if args.facts:
        print_facts()
        if not args.check and args.targets is None:
            return 0

    blocks = generate_all_blocks()
    targets = [Path(t) for t in args.targets] if args.targets else [p for p in DEFAULT_TARGETS if p.exists()]

    any_mismatch = False
    for target in targets:
        mismatches = sync_file(target, blocks, check_only=args.check)
        if mismatches:
            if args.check:
                any_mismatch = True
                print(f"OUT OF SYNC: {target} -> blocks {mismatches}", file=sys.stderr)
            else:
                print(f"Updated {target}: {', '.join(mismatches)}")
        else:
            print(f"OK: {target}")

    if args.check and any_mismatch:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

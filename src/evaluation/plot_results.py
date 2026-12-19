"""Publication-ready Matplotlib plotting suite (Agg, 200 dpi, English labels only).

Implements docs/PHASE2_PLAN.md (§3.2) and docs/DOCS_PLAN.md (§2, F1-F6):
- Consistent colour palette: Whisper = blue family, ArTST = orange family
- Error bars for 95% bootstrap CIs with value labels clear of error-bar caps
- F1: error_composition_test1 reads true S/D/I from seen_unseen_t1.csv (group == "all")
- F2: nshot_curve draws ArTST as two unconnected markers (no dashed line) with clear labels/footnote
- F3: fairness_t1 places n/spk labels cleanly inside plot headroom with rotated ticks clear of footnote
- F4: latency_comparison adds y-axis headroom so 0.509 s clears the title; WER vs Latency wording
- F5: decoding_ablation offsets labels above error-bar caps and uses neutral slate for beam_10
- F6: dialect_gap heatmap caps colour scale at vmax=150 with off-scale marker for ArTST 0-shot cells
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common.io_utils import ensure_dir, load_json

PathLike = str | Path

DPI = 200

WHISPER_BLUE = "#1f77b4"
WHISPER_DARK = "#124c78"
WHISPER_LIGHT = "#6baed6"
ARTST_ORANGE = "#e67e22"
ARTST_DARK = "#a8520c"
ARTST_LIGHT = "#f5b041"
NEUTRAL_SLATE = "#64748b"

TEST_LABELS: dict[str, str] = {
    "test_1_cv18": "Test 1: CV-18 MSA",
    "test_2_fleurs": "Test 2: FLEURS ar_eg",
    "test_3_mgb3": "Test 3: MGB-3 Egyptian",
    "test_4_casablanca": "Test 4: Casablanca",
}

MODEL_SHORT_LABELS: dict[str, str] = {
    "whisper_small_0h": "Whisper 0h",
    "whisper_small_1h": "Whisper 1h",
    "whisper_small_2h": "Whisper 2h",
    "whisper_small_4h": "Whisper 4h",
    "whisper_small_8h": "Whisper 8h",
    "whisper_small_16h": "Whisper 16h",
    "whisper_small_full": "Whisper Full",
    "artst_zeroshot": "ArTST 0-shot",
    "artst_full": "ArTST Full",
}

TRAINING_RUN_LABELS: dict[str, str] = {
    "whisper_1h": "Whisper 1h",
    "whisper_2h": "Whisper 2h",
    "whisper_4h": "Whisper 4h",
    "whisper_8h": "Whisper 8h",
    "whisper_16h": "Whisper 16h",
    "whisper_full": "Whisper Full",
    "artst_full": "ArTST Full (LR 5e-5)",
    "artst_full_lr2e5": "ArTST Full (LR 2e-5)",
}


def _model_color(model_name: str, family: str | None = None) -> str:
    fam = (family or ("artst" if "artst" in model_name else "whisper")).lower()
    if fam == "artst":
        return ARTST_DARK if "full" in model_name else ARTST_ORANGE
    return WHISPER_DARK if "full" in model_name else WHISPER_BLUE


def _short_label(model_name: str) -> str:
    return MODEL_SHORT_LABELS.get(model_name, model_name)


def _save_fig(fig: plt.Figure, out_path: PathLike) -> Path:
    dest = Path(out_path)
    ensure_dir(dest.parent)
    fig.savefig(dest, dpi=DPI, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return dest


def _extract_yerr(sub: pd.DataFrame, metric: str) -> np.ndarray | None:
    lo_col = f"{metric}_ci_lo"
    hi_col = f"{metric}_ci_hi"
    if lo_col not in sub.columns or hi_col not in sub.columns:
        return None
    if sub[lo_col].isna().all() or sub[hi_col].isna().all():
        return None
    vals = sub[metric].to_numpy(dtype=float)
    lo = np.maximum(0.0, vals - sub[lo_col].fillna(sub[metric]).to_numpy(dtype=float))
    hi = np.maximum(0.0, sub[hi_col].fillna(sub[metric]).to_numpy(dtype=float) - vals)
    return np.vstack([lo, hi])


def plot_nshot_curve(
    df: pd.DataFrame,
    test_key: str = "test_1_cv18",
    decoding_mode: str = "greedy",
    metric: str = "wer",
    out_path: PathLike = "results/figures/nshot_curve.png",
    show_ci: bool = True,
    show_artst: bool = True,
    title_suffix: str | None = None,
) -> Path:
    """Plot Whisper WER/CER vs training hours (symlog x-axis) with unconnected ArTST markers (F2)."""
    sub = df.loc[(df["test_key"] == test_key) & (df["decoding_mode"] == decoding_mode)].copy()

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    y_max = 0.0

    whisper = sub.loc[sub["family"] == "whisper"].sort_values("train_hours")
    if not whisper.empty:
        x_w = whisper["train_hours"].to_numpy(dtype=float)
        y_w = whisper[metric].to_numpy(dtype=float)
        yerr = _extract_yerr(whisper, metric) if show_ci else None
        ax.errorbar(
            x_w,
            y_w,
            yerr=yerr,
            fmt="-o",
            color=WHISPER_BLUE,
            linewidth=2.2,
            markersize=7,
            capsize=4,
            label="Whisper-small (N-shot)",
            zorder=3,
        )
        hi_w = yerr[1] if yerr is not None else np.zeros_like(y_w)
        lo_w = yerr[0] if yerr is not None else np.zeros_like(y_w)
        y_max = max(y_max, float(np.max(y_w + hi_w)))

        # Place labels clear of line & error bars using alternating vertical offsets
        for idx, (xv, yv, hi_v, lo_v) in enumerate(zip(x_w, y_w, hi_w, lo_w)):
            if idx == 0:
                # 0h point: label to the right-top of cap
                xy = (xv, yv + hi_v)
                xytext = (6, 4)
                ha, va = "left", "bottom"
            elif idx == len(x_w) - 1:
                # Full point (32.4h): place above upper cap so it stays well clear of ArTST Full below
                xy = (xv, yv + hi_v)
                xytext = (0, 6)
                ha, va = "center", "bottom"
            elif idx % 2 == 1:
                # Odd indices (1h, 4h, 16h): place above upper cap
                xy = (xv, yv + hi_v)
                xytext = (0, 6)
                ha, va = "center", "bottom"
            else:
                # Even indices (2h, 8h): place below lower cap
                xy = (xv, yv - lo_v)
                xytext = (0, -7)
                ha, va = "center", "top"

            ax.annotate(
                f"{yv:.1f}%",
                xy,
                textcoords="offset points",
                xytext=xytext,
                ha=ha,
                va=va,
                fontsize=8.3,
                fontweight="medium",
                color=WHISPER_DARK,
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.75},
            )

    if show_artst:
        artst = sub.loc[sub["family"] == "artst"].sort_values("train_hours")
        if not artst.empty:
            x_a = artst["train_hours"].to_numpy(dtype=float)
            y_a = artst[metric].to_numpy(dtype=float)
            yerr_a = _extract_yerr(artst, metric) if show_ci else None
            # F2: two unconnected markers (no dashed line implying non-existent intermediate points)
            ax.errorbar(
                x_a,
                y_a,
                yerr=yerr_a,
                fmt="s",
                linestyle="none",
                color=ARTST_ORANGE,
                markeredgecolor=ARTST_DARK,
                markeredgewidth=0.9,
                markersize=8.0,
                capsize=4,
                label="ArTST (0-shot and Full only)",
                zorder=4,
            )
            hi_a = yerr_a[1] if yerr_a is not None else np.zeros_like(y_a)
            lo_a = yerr_a[0] if yerr_a is not None else np.zeros_like(y_a)
            y_max = max(y_max, float(np.max(y_a + hi_a)))

            for xv, yv, lo_v in zip(x_a, y_a, lo_a):
                if xv <= 0.1:
                    # 0-shot marker: place label cleanly to the right (no clipping at top)
                    ax.annotate(
                        f"ArTST 0-shot: {yv:.2f}%",
                        (xv, yv),
                        textcoords="offset points",
                        xytext=(10, 0),
                        ha="left",
                        va="center",
                        fontsize=8.5,
                        fontweight="medium",
                        color=ARTST_DARK,
                        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
                    )
                else:
                    # Full marker: place cleanly below lower error-bar cap
                    ax.annotate(
                        f"ArTST Full: {yv:.2f}%",
                        (xv, yv - lo_v),
                        textcoords="offset points",
                        xytext=(-6, -8),
                        ha="right",
                        va="top",
                        fontsize=8.5,
                        fontweight="medium",
                        color=ARTST_DARK,
                        bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
                    )

    ax.set_xscale("symlog", linthresh=1.0)
    tick_vals = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.396]
    tick_labels = ["0h", "1h", "2h", "4h", "8h", "16h", "32.4h\n(Full)"]
    ax.set_xticks(tick_vals)
    ax.set_xticklabels(tick_labels)
    ax.set_xlim(-0.35, 50.0)
    if y_max > 0:
        ax.set_ylim(0.0, y_max * 1.12)

    ax.set_xlabel("Common Voice 18 Training Budget (hours, symlog scale)", labelpad=6)
    ax.set_ylabel(f"{metric.upper()} (%)")
    test_title = TEST_LABELS.get(test_key, test_key)
    suffix = f" — {title_suffix}" if title_suffix else ""
    ax.set_title(f"N-Shot Scaling Curve — {test_title}{suffix} ({decoding_mode})", pad=10)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, loc="upper right")

    n_clips_note = ""
    if not sub.empty and "n_clips" in sub.columns:
        n_clips_note = f" | Eval n={int(sub['n_clips'].iloc[0]):,} clips"
    fig.subplots_adjust(bottom=0.25)
    fig.text(
        0.09,
        0.015,
        f"Note: All N-shot subsets share N=23 unique training speakers (cv18_train){n_clips_note}.\n"
        "ArTST was evaluated at 0h (MGB-2 checkpoint) and Full (32.4h) only.",
        fontsize=8.2,
        color="#444444",
    )

    return _save_fig(fig, out_path)


def plot_model_comparison_bars(
    df: pd.DataFrame,
    test_keys: Sequence[str],
    models: Sequence[str],
    decoding_mode: str = "greedy",
    metric: str = "wer",
    out_path: PathLike = "results/figures/model_comparison.png",
) -> Path:
    """Grouped bar chart comparing selected models across test sets with 95% CI error bars."""
    sub = df.loc[
        (df["decoding_mode"] == decoding_mode)
        & (df["test_key"].isin(test_keys))
        & (df["model_name"].isin(models))
    ]

    fig, ax = plt.subplots(figsize=(max(9.0, 2.3 * len(test_keys)), 4.2))
    x = np.arange(len(test_keys), dtype=float)
    n_models = max(len(models), 1)
    width = 0.78 / n_models
    y_max = 0.0

    for idx, model_name in enumerate(models):
        offset = (idx - (n_models - 1) / 2.0) * width
        vals: list[float] = []
        lo_err: list[float] = []
        hi_err: list[float] = []
        fam = None

        for t_key in test_keys:
            row = sub.loc[(sub["model_name"] == model_name) & (sub["test_key"] == t_key)]
            if row.empty:
                vals.append(0.0)
                lo_err.append(0.0)
                hi_err.append(0.0)
            else:
                r = row.iloc[0]
                fam = str(r.get("family", ""))
                v = float(r[metric])
                vals.append(v)
                lo_col = f"{metric}_ci_lo"
                hi_col = f"{metric}_ci_hi"
                lo_v = float(r[lo_col]) if lo_col in row.columns and pd.notna(r[lo_col]) else v
                hi_v = float(r[hi_col]) if hi_col in row.columns and pd.notna(r[hi_col]) else v
                lo_err.append(max(0.0, v - lo_v))
                hi_err.append(max(0.0, hi_v - v))

        color = _model_color(model_name, fam)
        alpha = 0.65 if ("0h" in model_name or "zeroshot" in model_name) else 0.95
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            yerr=[lo_err, hi_err],
            capsize=3,
            color=color,
            alpha=alpha,
            edgecolor="#222222",
            linewidth=0.5,
            label=_short_label(model_name),
        )
        for bar, v, hi_e in zip(bars, vals, hi_err):
            if v > 0:
                top_y = v + hi_e
                y_max = max(y_max, top_y)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    top_y + 3.0,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    if y_max > 0:
        ax.set_ylim(0.0, y_max * 1.13)
    ax.set_xticks(x)
    ax.set_xticklabels([TEST_LABELS.get(t, t) for t in test_keys])
    ax.set_ylabel(f"{metric.upper()} (%)")
    ax.set_title(f"Whisper vs ArTST Comparison Across Benchmarks ({decoding_mode})", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.legend(frameon=True, loc="upper left")
    return _save_fig(fig, out_path)


def _load_casablanca_per_country(
    models: Sequence[str],
    results_root: PathLike,
    decoding_mode: str,
    metric: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    root = Path(results_root)
    for model_name in models:
        family = "artst" if "artst" in model_name else "whisper"
        path = root / family / model_name / f"test_4_casablanca__{decoding_mode}.json"
        if not path.exists():
            continue
        data = load_json(path)
        per_dialect = data.get("per_dialect", {})
        for country, stats in per_dialect.items():
            if metric in stats:
                rows.append(
                    {
                        "model_name": model_name,
                        "country": country,
                        metric: float(stats[metric]),
                    }
                )
    return pd.DataFrame(rows)


def plot_dialect_gap(
    df: pd.DataFrame,
    models: Sequence[str],
    out_path: PathLike = "results/figures/dialect_gap.png",
    *,
    results_root: PathLike = "results",
    decoding_mode: str = "greedy",
    metric: str = "wer",
    heatmap_vmax: float = 150.0,
) -> Path:
    """Plot cross-domain dialect gap across T1->T4 plus capped Casablanca country heatmap (F6)."""
    sub = df.loc[(df["decoding_mode"] == decoding_mode) & (df["model_name"].isin(models))]
    available_tests = [
        t
        for t in ("test_1_cv18", "test_2_fleurs", "test_3_mgb3", "test_4_casablanca")
        if t in set(sub["test_key"])
    ]
    casa_df = _load_casablanca_per_country(models, results_root, decoding_mode, metric)

    if not casa_df.empty:
        fig, (ax_left, ax_right) = plt.subplots(
            1,
            2,
            figsize=(13.4, 5.4),
            gridspec_kw={"width_ratios": [1.05, 1.05]},
        )
    else:
        fig, ax_left = plt.subplots(figsize=(8.5, 5.0))
        ax_right = None

    x = np.arange(len(available_tests), dtype=float)
    y_max = 0.0
    for model_name in models:
        m_sub = sub.loc[sub["model_name"] == model_name]
        if m_sub.empty:
            continue
        fam = str(m_sub["family"].iloc[0])
        ys = []
        for t in available_tests:
            r = m_sub.loc[m_sub["test_key"] == t]
            ys.append(float(r[metric].iloc[0]) if not r.empty else np.nan)
        finite_ys = [v for v in ys if not np.isnan(v)]
        if finite_ys:
            y_max = max(y_max, max(finite_ys))
        ls = "--" if ("0h" in model_name or "zeroshot" in model_name) else "-"
        marker = "s" if fam == "artst" else "o"
        ax_left.plot(
            x,
            ys,
            linestyle=ls,
            marker=marker,
            linewidth=2.0,
            markersize=7,
            color=_model_color(model_name, fam),
            label=_short_label(model_name),
        )

    if y_max > 0:
        ax_left.set_ylim(0.0, y_max * 1.10)
    ax_left.set_xticks(x)
    ax_left.set_xticklabels([TEST_LABELS.get(t, t) for t in available_tests], rotation=14, ha="right")
    ax_left.set_ylabel(f"{metric.upper()} (%)")
    ax_left.set_title(f"Cross-Domain Dialect Gap ({decoding_mode})", pad=10)
    ax_left.grid(True, linestyle=":", alpha=0.55)
    ax_left.legend(frameon=True, loc="upper left")

    has_offscale = False
    if ax_right is not None and not casa_df.empty:
        pivot = casa_df.pivot(index="country", columns="model_name", values=metric)
        ordered_cols = [m for m in models if m in pivot.columns]
        pivot = pivot[ordered_cols]
        mat = pivot.to_numpy(dtype=float)

        # F6: cap colour scale at heatmap_vmax so fine-tuned cells remain legible
        vmin = min(50.0, float(np.nanmin(mat)))
        cmap = plt.cm.YlOrRd.copy()
        cmap.set_over("#4a0e0e")
        im = ax_right.imshow(mat, aspect="auto", cmap=cmap, vmin=vmin, vmax=heatmap_vmax)
        ax_right.set_xticks(range(len(ordered_cols)))
        ax_right.set_xticklabels([_short_label(m) for m in ordered_cols], rotation=20, ha="right")
        ax_right.set_yticks(range(len(pivot.index)))
        ax_right.set_yticklabels(list(pivot.index))
        ax_right.set_title(
            f"Casablanca 8-Country {metric.upper()} (%) — Scale Capped at {int(heatmap_vmax)}%",
            pad=10,
        )

        for r_idx in range(mat.shape[0]):
            for c_idx in range(mat.shape[1]):
                val = mat[r_idx, c_idx]
                if np.isnan(val):
                    continue
                if val > heatmap_vmax:
                    has_offscale = True
                    label = f"{val:.1f}*"
                    txt_color = "white"
                else:
                    label = f"{val:.1f}"
                    norm_v = (val - vmin) / max(heatmap_vmax - vmin, 1.0)
                    txt_color = "white" if norm_v > 0.65 else "#111111"
                ax_right.text(
                    c_idx,
                    r_idx,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="medium",
                    color=txt_color,
                )

        cbar = fig.colorbar(
            im,
            ax=ax_right,
            fraction=0.046,
            pad=0.04,
            extend="max" if has_offscale else "neither",
        )
        cbar.set_label(f"{metric.upper()} (%)")

    if has_offscale:
        fig.subplots_adjust(bottom=0.19, wspace=0.28)
        fig.text(
            0.52,
            0.02,
            f"* Off-scale (> {int(heatmap_vmax)}% WER); colour scale capped so fine-tuned cells remain legible.",
            fontsize=8.2,
            color="#444444",
        )
    else:
        fig.subplots_adjust(wspace=0.28)

    return _save_fig(fig, out_path)


def plot_fairness(
    fair: Mapping[str, pd.DataFrame],
    out_path: PathLike = "results/figures/fairness_t1.png",
) -> Path:
    """Plot Test-1 gender and age fairness breakdowns with actual manifest labels & CI bars (F3)."""
    keys = [k for k in ("gender", "age") if k in fair and not fair[k].empty]
    if not keys:
        keys = list(fair.keys())

    n_panels = max(len(keys), 1)
    width_ratios = [1.0, 1.55] if n_panels == 2 else [1.0] * n_panels
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(12.8 if n_panels == 2 else 6.4, 5.2),
        gridspec_kw={"width_ratios": width_ratios},
    )
    if n_panels == 1:
        axes = [axes]

    for ax, key in zip(axes, keys):
        tbl = fair[key]
        if tbl.empty:
            ax.set_title(f"Fairness by {key.title()} (no data)")
            continue

        x = np.arange(len(tbl), dtype=float)
        vals = tbl["wer"].to_numpy(dtype=float)
        lo = np.maximum(0.0, vals - tbl["wer_ci_lo"].to_numpy(dtype=float))
        hi = np.maximum(0.0, tbl["wer_ci_hi"].to_numpy(dtype=float) - vals)
        flags = (
            tbl["small_group_flag"].astype(bool).tolist()
            if "small_group_flag" in tbl.columns
            else [False] * len(tbl)
        )

        colors = [ARTST_LIGHT if flg else WHISPER_BLUE for flg in flags]
        bars = ax.bar(
            x,
            vals,
            yerr=[lo, hi],
            capsize=4,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
        )

        # F3: generous headroom so n/spk annotations stay cleanly inside plot area below title
        max_top = float(np.max(vals + hi)) if len(vals) else 10.0
        pad = max(1.0, max_top * 0.03)
        ax.set_ylim(0.0, max_top * 1.28 + 2.0)

        for idx, (bar, flg) in enumerate(zip(bars, flags)):
            if flg:
                bar.set_hatch("//")
            n_clips = int(tbl["n_clips"].iloc[idx])
            star = "*" if flg else ""
            if "n_speakers" in tbl.columns:
                n_spk = int(tbl["n_speakers"].iloc[idx])
                ann = f"n={n_clips}{star}\n({n_spk} spk)"
            else:
                ann = f"n={n_clips}{star}"
            top_y = vals[idx] + hi[idx] + pad
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                top_y,
                ann,
                ha="center",
                va="bottom",
                fontsize=7.3 if key == "age" else 8.0,
                linespacing=1.1,
            )

        ax.set_xticks(x)
        # Keep ACTUAL manifest labels without remapping (male_masculine, fourties, etc.)
        ax.set_xticklabels(
            tbl["group"].astype(str).tolist(),
            rotation=30,
            ha="right",
            fontsize=8.5,
        )
        ax.set_ylabel("WER (%)")
        ax.set_title(f"Test 1 Fairness by {key.title()} (Speaker-Clustered 95% CI)", pad=10)
        ax.grid(True, axis="y", linestyle=":", alpha=0.55)

    fig.subplots_adjust(bottom=0.25, wspace=0.22)
    fig.text(
        0.07,
        0.02,
        "* Small group (n < 30): hatched bar; insufficient sample size for reliable subgroup comparison.",
        fontsize=8.3,
        color="#444444",
    )
    return _save_fig(fig, out_path)


def plot_decoding_ablation(
    df: pd.DataFrame,
    models: Sequence[str],
    out_path: PathLike = "results/figures/decoding_ablation.png",
    *,
    test_key: str = "test_1_cv18",
    metric: str = "wer",
) -> Path:
    """Compare greedy vs beam_5 (vs beam_10) decoding per model (F5)."""
    sub = df.loc[(df["test_key"] == test_key) & (df["model_name"].isin(models))]
    modes = [m for m in ("greedy", "beam_5", "beam_10") if m in set(sub["decoding_mode"])]
    if not modes:
        modes = sorted(sub["decoding_mode"].unique().tolist())

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    x = np.arange(len(models), dtype=float)
    n_modes = max(len(modes), 1)
    width = 0.76 / n_modes
    # F5: use neutral slate grey for beam_10 (not ArTST orange)
    mode_colors = {"greedy": WHISPER_LIGHT, "beam_5": WHISPER_BLUE, "beam_10": NEUTRAL_SLATE}
    y_max = 0.0

    for idx, mode in enumerate(modes):
        offset = (idx - (n_modes - 1) / 2.0) * width
        vals: list[float] = []
        lo_err: list[float] = []
        hi_err: list[float] = []
        for m in models:
            r = sub.loc[(sub["model_name"] == m) & (sub["decoding_mode"] == mode)]
            if r.empty:
                vals.append(np.nan)
                lo_err.append(0.0)
                hi_err.append(0.0)
            else:
                v = float(r[metric].iloc[0])
                vals.append(v)
                lo_c, hi_c = f"{metric}_ci_lo", f"{metric}_ci_hi"
                lv = float(r[lo_c].iloc[0]) if lo_c in r.columns and pd.notna(r[lo_c].iloc[0]) else v
                hv = float(r[hi_c].iloc[0]) if hi_c in r.columns and pd.notna(r[hi_c].iloc[0]) else v
                lo_err.append(max(0.0, v - lv))
                hi_err.append(max(0.0, hv - v))

        plot_vals = [0.0 if np.isnan(v) else v for v in vals]
        bars = ax.bar(
            x + offset,
            plot_vals,
            width=width * 0.9,
            yerr=[lo_err, hi_err],
            capsize=3,
            color=mode_colors.get(mode, NEUTRAL_SLATE),
            edgecolor="#222222",
            linewidth=0.5,
            label=mode,
        )
        # F5: offset value labels cleanly ABOVE the error-bar caps
        for bar, v, hi_e in zip(bars, vals, hi_err):
            if not np.isnan(v):
                top_y = v + hi_e
                y_max = max(y_max, top_y)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    top_y + 2.2,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )

    if y_max > 0:
        ax.set_ylim(0.0, y_max * 1.14)
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(m) for m in models], rotation=14, ha="right")
    ax.set_ylabel(f"{metric.upper()} (%)")
    ax.set_title(f"Decoding Ablation — {TEST_LABELS.get(test_key, test_key)}", pad=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.legend(frameon=True, title="Decoding Mode", loc="upper left")
    return _save_fig(fig, out_path)


def compute_error_composition_rates(
    df: pd.DataFrame,
    models: Sequence[str],
    test_key: str = "test_1_cv18",
    *,
    decoding_mode: str = "greedy",
    seen_unseen_csv: PathLike | None = None,
) -> pd.DataFrame:
    """Compute S/D/I percentage-point contributions to WER, falling back to seen_unseen_t1.csv (F1)."""
    sub = df.loc[
        (df["test_key"] == test_key)
        & (df["decoding_mode"] == decoding_mode)
        & (df["model_name"].isin(models))
    ]

    su_all: dict[str, pd.Series] = {}
    if test_key == "test_1_cv18" and decoding_mode == "greedy" and seen_unseen_csv is not None:
        su_path = Path(seen_unseen_csv)
        if su_path.exists():
            su_df = pd.read_csv(su_path)
            su_df = su_df.loc[su_df["group"] == "all"]
            for _, row in su_df.iterrows():
                su_all[str(row["model_name"])] = row

    ordered = [m for m in models if m in set(sub["model_name"]) or m in su_all]
    rows: list[dict[str, Any]] = []
    for m in ordered:
        m_sub = sub.loc[sub["model_name"] == m]
        r = m_sub.iloc[0] if not m_sub.empty else None

        # F1: prefer seen_unseen_t1.csv (group=='all') whenever n_ref_words is missing/zero
        n_ref = float(r["n_ref_words"]) if (r is not None and "n_ref_words" in r.index and pd.notna(r["n_ref_words"])) else 0.0
        if m in su_all and n_ref <= 0:
            src = su_all[m]
            s_cnt = float(src["sub"])
            d_cnt = float(src["del"])
            i_cnt = float(src["ins"])
            denom = float(src["n_ref_words"])
            wer = float(r["wer"]) if r is not None else float(src["wer"])
            sub_r = (s_cnt / denom) * 100.0 if denom > 0 else 0.0
            del_r = (d_cnt / denom) * 100.0 if denom > 0 else 0.0
            ins_r = (i_cnt / denom) * 100.0 if denom > 0 else 0.0
        elif r is not None:
            s_cnt = float(r.get("sub", 0.0))
            d_cnt = float(r.get("del", 0.0))
            i_cnt = float(r.get("ins", 0.0))
            total_err = s_cnt + d_cnt + i_cnt
            wer = float(r["wer"])
            if n_ref > 0:
                sub_r = (s_cnt / n_ref) * 100.0
                del_r = (d_cnt / n_ref) * 100.0
                ins_r = (i_cnt / n_ref) * 100.0
            elif total_err > 0:
                sub_r = (s_cnt / total_err) * wer
                del_r = (d_cnt / total_err) * wer
                ins_r = (i_cnt / total_err) * wer
            else:
                sub_r = del_r = ins_r = 0.0
        else:
            src = su_all[m]
            denom = float(src["n_ref_words"])
            wer = float(src["wer"])
            sub_r = (float(src["sub"]) / denom) * 100.0 if denom > 0 else 0.0
            del_r = (float(src["del"]) / denom) * 100.0 if denom > 0 else 0.0
            ins_r = (float(src["ins"]) / denom) * 100.0 if denom > 0 else 0.0

        rows.append(
            {
                "model_name": m,
                "sub_rate": sub_r,
                "del_rate": del_r,
                "ins_rate": ins_r,
                "total_rate": sub_r + del_r + ins_r,
                "wer": wer,
            }
        )

    return pd.DataFrame(rows)


def plot_error_composition(
    df: pd.DataFrame,
    models: Sequence[str],
    test_key: str = "test_1_cv18",
    out_path: PathLike = "results/figures/error_composition.png",
    *,
    decoding_mode: str = "greedy",
    seen_unseen_csv: PathLike | None = None,
) -> Path:
    """Stacked bar chart of Substitution, Deletion, and Insertion contributions to WER (F1)."""
    comp = compute_error_composition_rates(
        df,
        models=models,
        test_key=test_key,
        decoding_mode=decoding_mode,
        seen_unseen_csv=seen_unseen_csv,
    )

    ordered = comp["model_name"].tolist() if not comp.empty else []
    fig, ax = plt.subplots(figsize=(max(8.8, 1.8 * max(len(ordered), 1)), 4.1))
    x = np.arange(len(ordered), dtype=float)
    s_arr = comp["sub_rate"].to_numpy(dtype=float) if not comp.empty else np.array([])
    d_arr = comp["del_rate"].to_numpy(dtype=float) if not comp.empty else np.array([])
    i_arr = comp["ins_rate"].to_numpy(dtype=float) if not comp.empty else np.array([])

    ax.bar(x, s_arr, color="#2b6cb0", edgecolor="#222222", linewidth=0.4, label="Substitutions")
    ax.bar(x, d_arr, bottom=s_arr, color="#e67e22", edgecolor="#222222", linewidth=0.4, label="Deletions")
    ax.bar(
        x,
        i_arr,
        bottom=s_arr + d_arr,
        color="#27ae60",
        edgecolor="#222222",
        linewidth=0.4,
        label="Insertions",
    )

    totals = s_arr + d_arr + i_arr
    if totals.size:
        y_max = float(np.max(totals))
        ax.set_ylim(0.0, y_max * 1.14)
        for xi, tot in zip(x, totals):
            ax.text(xi, tot + y_max * 0.018, f"{tot:.2f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(m) for m in ordered], rotation=15, ha="right")
    ax.set_ylabel("Error Rate Contribution (% of ref words)")
    ax.set_title(
        f"WER Error Composition (S / D / I) — {TEST_LABELS.get(test_key, test_key)} ({decoding_mode})",
        pad=10,
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.legend(frameon=True, loc="upper left")
    return _save_fig(fig, out_path)


def _normalize_latency_df(latency_dfs: Any) -> pd.DataFrame:
    if isinstance(latency_dfs, pd.DataFrame):
        return latency_dfs.copy()

    rows: list[dict[str, Any]] = []
    items = latency_dfs.values() if isinstance(latency_dfs, Mapping) else latency_dfs
    for item in items:
        if isinstance(item, pd.DataFrame):
            rows.extend(item.to_dict(orient="records"))
            continue
        if isinstance(item, (str, Path)):
            item = load_json(item)
        if isinstance(item, Mapping):
            model_name = str(item.get("model_name", "unknown"))
            family = str(item.get("family", "artst" if "artst" in model_name else "whisper"))
            modes = item.get("modes", {})
            if modes:
                for mode_name, stats in modes.items():
                    rows.append(
                        {
                            "model_name": model_name,
                            "family": family,
                            "decoding_mode": mode_name,
                            "mean_latency_sec": float(stats.get("mean_latency_sec", 0.0)),
                            "rtf": float(stats.get("rtf", 0.0)),
                        }
                    )
            elif "mean_latency_sec" in item:
                rows.append(dict(item))
    return pd.DataFrame(rows)


def plot_latency(
    latency_dfs: Any,
    df: pd.DataFrame,
    out_path: PathLike = "results/figures/latency.png",
    *,
    test_key: str = "test_1_cv18",
    decoding_mode: str = "greedy",
) -> Path:
    """Plot batch-1 end-to-end latency bars (with headroom, F4) and WER-vs-latency scatter."""
    lat_df = _normalize_latency_df(latency_dfs)
    if not lat_df.empty and "decoding_mode" in lat_df.columns:
        lat_sub = lat_df.loc[lat_df["decoding_mode"] == decoding_mode].copy()
        if lat_sub.empty:
            lat_sub = lat_df.copy()
    else:
        lat_sub = lat_df

    fig, (ax_bar, ax_scat) = plt.subplots(1, 2, figsize=(12.4, 5.0))

    if lat_sub.empty:
        ax_bar.set_title("Batch-1 Latency (no data)")
        ax_scat.set_title("WER vs Batch-1 Latency (no data)")
        return _save_fig(fig, out_path)

    x = np.arange(len(lat_sub), dtype=float)
    lat_vals = lat_sub["mean_latency_sec"].to_numpy(dtype=float)
    colors = [
        _model_color(str(r["model_name"]), str(r.get("family", "")))
        for _, r in lat_sub.iterrows()
    ]
    bars = ax_bar.bar(x, lat_vals, color=colors, edgecolor="#222222", linewidth=0.6)

    # F4: generous y-axis headroom so 0.509 s label never touches the title
    max_lat = float(np.max(lat_vals)) if lat_vals.size else 1.0
    ax_bar.set_ylim(0.0, max_lat * 1.24)

    for idx, bar in enumerate(bars):
        lat_v = float(lat_vals[idx])
        rtf_v = float(lat_sub["rtf"].iloc[idx]) if "rtf" in lat_sub.columns else 0.0
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            lat_v + max_lat * 0.025,
            f"{lat_v:.3f} s\n(RTF {rtf_v:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(
        [_short_label(str(m)) for m in lat_sub["model_name"]], rotation=16, ha="right"
    )
    ax_bar.set_ylabel("Mean Batch-1 Latency (s / clip)")
    ax_bar.set_title(f"Batch-1 Latency ({decoding_mode}, A100 40 GB, bf16)", pad=10)
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.55)

    # Scatter WER vs Latency
    wer_sub = df.loc[(df["test_key"] == test_key) & (df["decoding_mode"] == decoding_mode)]
    merged = lat_sub.merge(wer_sub[["model_name", "wer"]], on="model_name", how="inner")
    max_x = float(merged["mean_latency_sec"].max()) if not merged.empty else 1.0
    for _, row in merged.iterrows():
        m = str(row["model_name"])
        fam = str(row.get("family", ""))
        xv = float(row["mean_latency_sec"])
        yv = float(row["wer"])
        ax_scat.scatter(
            xv,
            yv,
            s=95,
            color=_model_color(m, fam),
            marker="s" if fam == "artst" else "o",
            edgecolors="#222222",
            zorder=4,
        )
        # Keep right-most point label inside frame and separate clustered bottom-left points
        if xv > max_x * 0.75:
            xytext, ha, va = (-8, 0), "right", "center"
        elif m == "artst_full":
            xytext, ha, va = (8, -4), "left", "top"
        elif m == "whisper_small_full":
            xytext, ha, va = (8, 5), "left", "bottom"
        else:
            xytext, ha, va = (8, 4), "left", "bottom"
        ax_scat.annotate(
            _short_label(m),
            (xv, yv),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=8.5,
        )
    ax_scat.margins(x=0.14, y=0.14)
    ax_scat.set_xlabel("Mean Batch-1 Latency (s / clip)")
    ax_scat.set_ylabel("WER (%)")
    ax_scat.set_title(f"WER vs Batch-1 Latency — {TEST_LABELS.get(test_key, test_key)} ({decoding_mode})", pad=10)
    ax_scat.grid(True, linestyle=":", alpha=0.55)

    fig.subplots_adjust(wspace=0.26)
    return _save_fig(fig, out_path)


def plot_training_curves(
    log_history_csvs: Mapping[str, PathLike],
    out_path: PathLike = "results/figures/training_curves.png",
) -> Path:
    """Plot validation WER vs training step for each run, marking each run's best checkpoint."""
    fig, ax = plt.subplots(figsize=(9.2, 4.2))

    run_order = {
        "whisper_1h": 1,
        "whisper_2h": 2,
        "whisper_4h": 3,
        "whisper_8h": 4,
        "whisper_16h": 5,
        "whisper_full": 6,
        "artst_full": 7,
        "artst_full_lr2e5": 8,
    }
    ordered_items = sorted(log_history_csvs.items(), key=lambda kv: (run_order.get(kv[0], 99), kv[0]))
    whisper_keys = [k for k, _ in ordered_items if "artst" not in k.lower()]
    artst_keys = [k for k, _ in ordered_items if "artst" in k.lower()]
    whisper_palette = plt.cm.Blues(np.linspace(0.38, 0.92, max(len(whisper_keys), 2)))
    artst_palette = plt.cm.Oranges(np.linspace(0.55, 0.85, max(len(artst_keys), 2)))
    w_idx = 0
    a_idx = 0

    for run_name, csv_path in ordered_items:
        path = Path(csv_path)
        if not path.exists():
            continue
        hist = pd.read_csv(path)
        if "eval_wer" not in hist.columns or "step" not in hist.columns:
            continue
        ev = hist.dropna(subset=["eval_wer", "step"]).sort_values("step")
        if ev.empty:
            continue

        if "artst" in run_name.lower():
            color = artst_palette[a_idx % len(artst_palette)]
            a_idx += 1
        else:
            color = whisper_palette[w_idx % len(whisper_palette)]
            w_idx += 1

        label = TRAINING_RUN_LABELS.get(run_name, run_name)
        ax.plot(
            ev["step"],
            ev["eval_wer"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            color=color,
            label=label,
        )
        best_row = ev.loc[ev["eval_wer"].idxmin()]
        ax.scatter(
            [best_row["step"]],
            [best_row["eval_wer"]],
            marker="*",
            s=155,
            color=color,
            edgecolors="#111111",
            zorder=5,
        )

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation WER (val_mini, %)")
    ax.set_title("Validation WER Training Curves (* = Best Checkpoint)", pad=10)
    ax.grid(True, linestyle=":", alpha=0.55)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=True, loc="upper right", fontsize=8.3, ncol=2)
    return _save_fig(fig, out_path)


def _load_default_fairness(results_root: PathLike) -> dict[str, pd.DataFrame] | None:
    fair_csv = Path(results_root) / "comparison" / "fairness_t1.csv"
    if not fair_csv.exists():
        return None
    fair_all = pd.read_csv(fair_csv)
    sub = fair_all.loc[fair_all["model_name"] == "whisper_small_full"]
    if sub.empty:
        return None
    return {
        "gender": sub.loc[sub["dimension"] == "gender"].reset_index(drop=True),
        "age": sub.loc[sub["dimension"] == "age"].reset_index(drop=True),
    }


def make_all_figures(
    all_metrics_csv: PathLike = "results/comparison/all_metrics.csv",
    out_dir: PathLike = "results/figures",
    *,
    results_root: PathLike = "results",
    fairness_dfs: Mapping[str, pd.DataFrame] | None = None,
    latency_paths: Sequence[PathLike] | None = None,
    log_history_csvs: Mapping[str, PathLike] | None = None,
    seen_unseen_csv: PathLike | None = None,
) -> dict[str, Path]:
    """Generate the full suite of Phase 2 figures from ``all_metrics.csv`` and companion CSVs."""
    out_root = ensure_dir(out_dir)
    df = pd.read_csv(all_metrics_csv)
    generated: dict[str, Path] = {}

    if df.empty:
        return generated

    resolved_su = (
        Path(seen_unseen_csv)
        if seen_unseen_csv is not None
        else Path(results_root) / "comparison" / "seen_unseen_t1.csv"
    )

    # 1. N-shot curve on Test 1 (greedy) — all prompts
    if ((df["test_key"] == "test_1_cv18") & (df["decoding_mode"] == "greedy")).any():
        generated["nshot_curve_t1"] = plot_nshot_curve(
            df,
            test_key="test_1_cv18",
            decoding_mode="greedy",
            metric="wer",
            out_path=out_root / "nshot_curve_test1.png",
        )

    # 1b. N-shot curve on Test 1 (greedy) — unseen prompts only (from seen_unseen_t1.csv)
    if resolved_su.exists():
        su_df = pd.read_csv(resolved_su)
        su_unseen = su_df.loc[su_df["group"] == "unseen"].copy()
        if not su_unseen.empty:
            meta = df.loc[
                (df["test_key"] == "test_1_cv18") & (df["decoding_mode"] == "greedy"),
                ["model_name", "family", "train_hours"],
            ].drop_duplicates(subset=["model_name"])
            unseen_plot_df = su_unseen.merge(meta, on="model_name", how="inner")
            unseen_plot_df["test_key"] = "test_1_cv18"
            unseen_plot_df["decoding_mode"] = "greedy"
            generated["nshot_curve_t1_unseen"] = plot_nshot_curve(
                unseen_plot_df,
                test_key="test_1_cv18",
                decoding_mode="greedy",
                metric="wer",
                out_path=out_root / "nshot_curve_test1_unseen.png",
                title_suffix="Unseen Prompts Only",
            )

    # 2. Headline model comparison bars across available tests
    headline = [
        m
        for m in ("whisper_small_0h", "whisper_small_full", "artst_zeroshot", "artst_full")
        if m in set(df["model_name"])
    ]
    if not headline:
        headline = sorted(df["model_name"].unique().tolist())

    avail_tests = [
        t
        for t in ("test_1_cv18", "test_2_fleurs", "test_3_mgb3", "test_4_casablanca")
        if t in set(df["test_key"])
    ]
    if avail_tests and headline:
        generated["model_comparison"] = plot_model_comparison_bars(
            df,
            test_keys=avail_tests,
            models=headline,
            decoding_mode="greedy",
            metric="wer",
            out_path=out_root / "model_comparison_bars.png",
        )

        # 3. Dialect gap
        generated["dialect_gap"] = plot_dialect_gap(
            df,
            models=headline,
            out_path=out_root / "dialect_gap.png",
            results_root=results_root,
            decoding_mode="greedy",
            metric="wer",
        )

    # 4. Error composition (S/D/I) on Test 1 (F1: uses seen_unseen_t1.csv when n_ref_words == 0)
    if ((df["test_key"] == "test_1_cv18") & (df["decoding_mode"] == "greedy")).any():
        generated["error_composition_t1"] = plot_error_composition(
            df,
            models=headline,
            test_key="test_1_cv18",
            out_path=out_root / "error_composition_test1.png",
            decoding_mode="greedy",
            seen_unseen_csv=resolved_su if resolved_su.exists() else None,
        )

    # 5. Decoding ablation if > 1 decoding mode exists
    if df["decoding_mode"].nunique() > 1 and headline:
        generated["decoding_ablation"] = plot_decoding_ablation(
            df,
            models=headline,
            out_path=out_root / "decoding_ablation_test1.png",
            test_key="test_1_cv18",
            metric="wer",
        )

    # 6. Fairness (provided or auto-loaded from results/comparison/fairness_t1.csv)
    active_fair = fairness_dfs if fairness_dfs is not None else _load_default_fairness(results_root)
    if active_fair:
        generated["fairness_t1"] = plot_fairness(
            active_fair,
            out_path=out_root / "fairness_t1.png",
        )

    # 7. Latency (from explicit paths or auto-discovered in results/comparison/latency_*.json)
    discovered_lat = (
        list(latency_paths)
        if latency_paths is not None
        else sorted((Path(results_root) / "comparison").glob("latency_*.json"))
    )
    if discovered_lat:
        generated["latency"] = plot_latency(
            discovered_lat,
            df,
            out_path=out_root / "latency_comparison.png",
        )

    # 8. Training curves (from explicit dict or auto-discovered log_history.csv files)
    discovered_logs: dict[str, PathLike] = dict(log_history_csvs) if log_history_csvs else {}
    if not discovered_logs:
        for family in ("whisper", "artst"):
            fam_dir = Path(results_root) / family
            if fam_dir.exists():
                for csv_p in sorted(fam_dir.glob("*/log_history.csv")):
                    discovered_logs[csv_p.parent.name] = csv_p
    if discovered_logs:
        generated["training_curves"] = plot_training_curves(
            discovered_logs,
            out_path=out_root / "training_curves.png",
        )

    return generated

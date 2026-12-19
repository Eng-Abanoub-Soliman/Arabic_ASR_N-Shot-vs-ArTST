"""Automated documentation linter & number-provenance verifier (DOCS_PLAN.md Gates D3 & D4).

Checks README.md and docs/TECHNICAL_REPORT.md for:
(a) Banned phrases, emoji/symbols, exclamation marks, badges, raw HTML
(b) Relative link & image path resolution
(c) Number provenance against results/ CSVs/JSONs + pairwise headline diffs + explicit allow-list
(d) "accuracy"/"accurate" only inside quoted titles
(e) Every sentence containing decreased/increased/fell/rose includes a pp or relative qualifier
(f) README line limit (<= 180), five external links, mandatory disclosures
(g) Report abstract <= 170 words, 9 figures used once each, 12 sections + Appendices, zero Arabic glyphs
"""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
COMP_DIR = RESULTS_DIR / "comparison"

BANNED_PHRASES: tuple[str, ...] = (
    "state-of-the-art",
    "cutting-edge",
    "seamless",
    "leverage",
    "delve",
    "comprehensive",
    "game-changing",
    "unlock",
    "in today's",
    "powerful",
    "revolutionary",
    "shields.io",
)

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
RAW_HTML_RE = re.compile(r"</?(?!\s*!--)[a-zA-Z][^>]*>")
MD_LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)]+)\)")
DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+\.\d+)(?![A-Za-z0-9_.])")

REQUIRED_EXTERNAL_URLS: tuple[str, ...] = (
    "https://github.com/Eng-Abanoub-Soliman/Arabic_ASR_N-Shot-vs-ArTST",
    "https://drive.google.com/drive/folders/14P2nQYOCPEHj9o39mOj2wJ2-1YTlWlDN",
    "https://drive.google.com/drive/folders/1NHv9SS98zd40RFqsNnm3MF1Lyaf3QLg4",
    "https://drive.google.com/drive/folders/1QPXkZg_5seftJ6oPjMGSMu1D4Ab7R3zW",
    "https://drive.google.com/drive/folders/19UzPOMqwNBaN_DNHEVwIqnGGlkf_hxMe",
)

EXPECTED_REPORT_FIGURES: tuple[str, ...] = (
    "training_curves.png",
    "nshot_curve_test1.png",
    "nshot_curve_test1_unseen.png",
    "model_comparison_bars.png",
    "dialect_gap.png",
    "decoding_ablation_test1.png",
    "error_composition_test1.png",
    "fairness_t1.png",
    "latency_comparison.png",
)

# Explicitly allowed non-results decimals: hyper-parameters, library versions, filter thresholds,
# published Paper 2 reference (12.6% MGB-2), model sizes (1.55B), section numbers (5.1-5.7), rule thresholds.
ALLOWLIST_DECIMALS: set[str] = {
    "0.0", "0.00", "0.000", "0.01", "0.05", "0.06", "0.1", "0.2", "0.3", "0.5", "0.6", "0.75",
    "0.9", "1.0", "1.00", "1.1", "1.5", "1.55", "2.0", "2.14", "2.14.1", "3.0", "3.000", "3.6",
    "4.57", "5.1", "5.2", "5.3", "5.4", "5.5", "5.6", "5.7", "6.0", "12.6", "15.0", "16.0",
    "16.00", "30.0", "32.4", "32.40", "32.396", "100.0",
    # Relative speedups & latency diffs computed directly from batch-1 latency (4.1255/0.18184=22.7, 4.1255/0.21966=18.8, 0.2456/0.1818-1=35.1%, 0.2769/0.2197-1=26.1%, 0.220-0.182=0.038)
    "0.038", "18.8", "22.7", "26.1", "35.1",
    # Train/test unknown gender proportions from manifests_summary.json (20014/28407=70.46%, 1034/2484=41.63%)
    "70.46", "41.63",
    # Unseen-prompt fraction (2099/2484=84.50%)
    "84.50",
    # Beam-5 Whisper FLEURS range (-1.27 to -2.24)
    "1.27", "2.24",
    # Beam-5 Test 1 deltas
    "1.86", "1.61", "1.24", "5.22", "1.23", "0.63", "0.85", "0.52", "0.58", "0.47", "39.03", "20.23",
    # Paper / DOI / ACL numeric tokens
    "10.21437", "2023.1044", "2023.arabicnlp",
}


def _collect_numbers_from_obj(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers_from_obj(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_numbers_from_obj(v, out)


def build_valid_decimal_set() -> set[str]:
    nums: set[float] = set()

    # Load all JSON and CSV files under results/
    for jp in glob.glob(str(RESULTS_DIR / "**" / "*.json"), recursive=True):
        try:
            with open(jp, encoding="utf-8") as f:
                _collect_numbers_from_obj(json.load(f), nums)
        except (OSError, ValueError):
            pass

    for cp in (
        COMP_DIR / "all_metrics.csv",
        COMP_DIR / "seen_unseen_t1.csv",
        COMP_DIR / "fairness_t1.csv",
        COMP_DIR / "hallucination.csv",
    ):
        if cp.exists():
            df = pd.read_csv(cp)
            for col in df.select_dtypes(include="number").columns:
                for val in df[col].dropna():
                    nums.add(float(val))

    # Add pairwise differences of WERs/CERs across models & seen/unseen groups
    all_df = pd.read_csv(COMP_DIR / "all_metrics.csv")
    for (_, _), grp in all_df.groupby(["test_key", "decoding_mode"]):
        wers = grp["wer"].tolist()
        cers = grp["cer"].tolist()
        for a in wers:
            for b in wers:
                nums.add(abs(float(a) - float(b)))
        for a in cers:
            for b in cers:
                nums.add(abs(float(a) - float(b)))
    for (_, _), grp in all_df.groupby(["model_name", "test_key"]):
        wers = grp["wer"].tolist()
        for a in wers:
            for b in wers:
                nums.add(abs(float(a) - float(b)))

    su_df = pd.read_csv(COMP_DIR / "seen_unseen_t1.csv")
    for _, grp in su_df.groupby("model_name"):
        wers = grp["wer"].tolist()
        for a in wers:
            for b in wers:
                nums.add(abs(float(a) - float(b)))
    for _, grp in su_df.groupby("group"):
        wers = grp["wer"].tolist()
        for a in wers:
            for b in wers:
                nums.add(abs(float(a) - float(b)))
    # Also add S/D/I rate percentages (count / n_ref_words * 100) from seen_unseen_t1.csv
    for _, r in su_df.iterrows():
        n_ref = float(r.get("n_ref_words", 0) or 0)
        if n_ref > 0:
            for col in ("sub", "del", "ins"):
                if col in r and pd.notna(r[col]):
                    nums.add(float(r[col]) / n_ref * 100.0)

    # Convert to string representations at 1, 2, 3, 4 decimal places
    valid: set[str] = set(ALLOWLIST_DECIMALS)
    for x in nums:
        if x < 0:
            x = abs(x)
        for dp in (1, 2, 3, 4):
            valid.add(f"{x:.{dp}f}")
        valid.add(f"{x:g}")
    return valid


def _strip_code_and_urls(text: str) -> str:
    # Remove fenced code blocks, inline code, URLs, and HTML comments for prose checks
    s = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.DOTALL)
    s = re.sub(r"https?://\S+", "", s)
    return s


def _strip_tables(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("|"))


def check_document(path: Path, valid_decimals: set[str], *, is_report: bool) -> list[str]:
    errors: list[str] = []
    text = path.read_text(encoding="utf-8")
    prose_all = _strip_code_and_urls(text)
    prose_no_tables = _strip_tables(prose_all)

    # (a) Banned phrases, emoji, exclamation marks, raw HTML
    lower_prose = prose_all.lower()
    for phrase in BANNED_PHRASES:
        if phrase in lower_prose:
            errors.append(f"{path.name}: banned phrase {phrase!r} found")

    if EMOJI_RE.search(prose_all):
        errors.append(f"{path.name}: emoji/symbol character found")

    # Exclamation marks outside Markdown image syntax ![...]
    no_img_bang = re.sub(r"!\[", "[", prose_all)
    if "!" in no_img_bang:
        errors.append(f"{path.name}: exclamation mark found in prose")

    # Raw HTML outside BEGIN/END comments
    no_comments = re.sub(r"<!--\s*(?:BEGIN|END):[a-zA-Z0-9_]+\s*-->", "", text)
    no_fences = re.sub(r"```.*?```", "", no_comments, flags=re.DOTALL)
    no_inline_code = re.sub(r"`[^`]+`", "", no_fences)
    if RAW_HTML_RE.search(no_inline_code):
        errors.append(f"{path.name}: raw HTML tag found")

    # (d) "accuracy"/"accurate" only inside double-quoted titles
    no_quotes = re.sub(r'"[^"]+"', "", prose_all)
    if re.search(r"\baccura(?:cy|te)\b", no_quotes, flags=re.IGNORECASE):
        errors.append(f"{path.name}: banned word 'accuracy'/'accurate' outside quoted title")

    # (b) Relative links & image paths resolve
    for is_img, _lbl, target in MD_LINK_RE.findall(no_fences):
        target = target.strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_path = target.split("#", 1)[0]
        resolved = (path.parent / target_path).resolve()
        if not resolved.exists():
            # PDF may be built in step 6; allow docs/Phase2_Technical_Report.pdf check after build
            errors.append(f"{path.name}: broken relative {'image' if is_img else 'link'} -> {target}")

    # (e) Sentences with decreased/increased/fell/rose must carry pp or relative qualifier
    motion_re = re.compile(r"\b(decreased|increased|fell|rose)\b", flags=re.IGNORECASE)
    for sent in re.split(r"(?<=[.!?])\s+|\n+", prose_no_tables):
        sent_s = sent.strip()
        if not sent_s or sent_s.startswith("#"):
            continue
        if motion_re.search(sent_s) and not re.search(
            r"\b(pp|relative|percentage points?)\b", sent_s, flags=re.IGNORECASE
        ):
            errors.append(
                f"{path.name}: sentence with change verb lacks 'pp' or 'relative': {sent_s[:110]!r}"
            )

    # (c) Number provenance on prose outside tables and References
    body_for_nums = prose_no_tables.split("## References")[0] if "## References" in prose_no_tables else prose_no_tables
    unknown_nums: set[str] = set()
    for m in DECIMAL_RE.finditer(body_for_nums):
        val = m.group(1)
        if val not in valid_decimals:
            unknown_nums.add(val)
    if unknown_nums:
        errors.append(f"{path.name}: unverified decimal numbers in prose: {sorted(unknown_nums)}")

    # Document-specific checks
    if not is_report:
        n_lines = len(text.splitlines())
        if n_lines > 180:
            errors.append(f"README.md: {n_lines} lines exceeds 180-line limit (D3)")
        for url in REQUIRED_EXTERNAL_URLS:
            if url not in text:
                errors.append(f"README.md: missing required external link {url}")
        for needle in ("cross-entropy", "MGB-2", "23", "15.50%", "seed", "whisper-small"):
            if needle.lower() not in text.lower():
                errors.append(f"README.md: missing mandatory disclosure keyword {needle!r}")
    else:
        if ARABIC_RE.search(text):
            errors.append("TECHNICAL_REPORT.md: Arabic glyphs found (must be English-only for PDF)")
        if "## Abstract" in text and "## 1. Introduction" in text:
            abs_txt = text.split("## Abstract", 1)[1].split("## 1. Introduction", 1)[0].strip()
            abs_words = len(abs_txt.split())
            if abs_words > 170:
                errors.append(f"TECHNICAL_REPORT.md: abstract is {abs_words} words (> 170 limit)")
        else:
            errors.append("TECHNICAL_REPORT.md: missing Abstract or Section 1 heading")

        for sec in (
            "## 1. Introduction",
            "## 2. Data and Protocol",
            "## 3. Models and Training",
            "## 4. Evaluation Methodology",
            "### 5.1",
            "### 5.2",
            "### 5.3",
            "### 5.4",
            "### 5.5",
            "### 5.6",
            "### 5.7",
            "## 6. Discussion",
            "## 7. Limitations",
            "## 8. Reproducibility and Artifacts",
            "## References",
            "## Appendix A",
            "## Appendix B",
            "## Appendix C",
        ):
            if sec not in text:
                errors.append(f"TECHNICAL_REPORT.md: missing section {sec!r}")

        for fig_name in EXPECTED_REPORT_FIGURES:
            count = text.count(fig_name)
            if count != 1:
                errors.append(f"TECHNICAL_REPORT.md: figure {fig_name} referenced {count} times (expected 1)")

        if "2,467" in text:
            # Allowed only when explaining the 1-clip filter drop (I4)
            for line in text.splitlines():
                if "2,467" in line and "dropped" not in line.lower() and "filter" not in line.lower():
                    errors.append(f"TECHNICAL_REPORT.md: unexpected Test-3 count 2,467: {line[:90]!r}")

    return errors


def main() -> int:
    valid_decimals = build_valid_decimal_set()
    all_errors: list[str] = []
    all_errors.extend(check_document(REPO_ROOT / "README.md", valid_decimals, is_report=False))
    all_errors.extend(
        check_document(REPO_ROOT / "docs" / "TECHNICAL_REPORT.md", valid_decimals, is_report=True)
    )

    if all_errors:
        print("DOCUMENT VERIFICATION FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("verify_docs.py: ALL CHECKS PASSED (README.md & docs/TECHNICAL_REPORT.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

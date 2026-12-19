"""Deterministic ReportLab Platypus PDF builder for docs/TECHNICAL_REPORT.md.

Implements docs/DOCS_PLAN.md (§1, §6, Gate D5) with refined publication styling:
- Restricted Markdown parser (ATX headings, paragraphs, pipe tables, images, flat lists,
  inline bold/italic/code/links); fails on HTML, nested lists, footnotes, or Arabic glyphs
- A4 white page, margins 25 mm L/R, 24 mm T, 22 mm B (160 mm text width)
- Embedded TrueType DejaVu fonts from matplotlib (Serif body, Sans headings/tables/captions,
  Mono inline code); restrained palette: deep slate-navy accent (#1E3A5F), charcoal body (#1F2328),
  classic blue underlined links (#1D4ED8), subtle header tint (#EEF2F6), soft alternating rows
  (#FAFAFA), thin horizontal dividers (#E2E8F0), and soft mint highlight (#ECFDF5 / #065F46) for
  best-in-column / best-in-row comparison metrics
- Crisp vector GitHub & Google Drive icons alongside clickable links (both icon and text carry /URI)
- Never-split KeepTogether wrapping for every table + source note fitting on one page
- PDF bookmarks mirroring H1/H2 + deterministic SHA-256 across rebuilds (`invariant=1`)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import matplotlib
from PIL import Image as PILImage
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    CondPageBreak,
    Flowable,
    HRFlowable,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB_BLOB_BASE = "https://github.com/Eng-Abanoub-Soliman/Arabic_ASR_N-Shot-vs-ArTST/blob/main/"

# Restrained, tasteful editorial colour palette
COLOR_BODY = colors.HexColor("#1F2328")
COLOR_ACCENT = colors.HexColor("#1E3A5F")
COLOR_LINK = "#1D4ED8"
COLOR_CAPTION = colors.HexColor("#4B5563")
COLOR_FOOTER = colors.HexColor("#6B7280")
COLOR_RULE_LIGHT = colors.HexColor("#CBD5E1")
COLOR_TBL_HEADER_BG = colors.HexColor("#EEF2F6")
COLOR_TBL_ROW_ALT = colors.HexColor("#FAFAFA")
COLOR_TBL_DIVIDER = colors.HexColor("#E2E8F0")
COLOR_BEST_BG = colors.HexColor("#ECFDF5")
COLOR_BEST_FG = colors.HexColor("#065F46")
COLOR_CARD_BG = colors.HexColor("#F8FAFC")

MARGIN_LR = 25 * mm
MARGIN_TOP = 24 * mm
MARGIN_BOTTOM = 22 * mm
TEXT_WIDTH = A4[0] - 2 * MARGIN_LR  # 160 mm

BRIEF_LINKS: list[tuple[str, str, str, str]] = [
    (
        "github",
        "GitHub repository",
        "https://github.com/Eng-Abanoub-Soliman/Arabic_ASR_N-Shot-vs-ArTST",
        "Code and manifests",
    ),
    (
        "drive",
        "Google Drive root",
        "https://drive.google.com/drive/folders/14P2nQYOCPEHj9o39mOj2wJ2-1YTlWlDN",
        "Shared Phase 2 workspace",
    ),
    (
        "drive",
        "Checkpoints",
        "https://drive.google.com/drive/folders/1NHv9SS98zd40RFqsNnm3MF1Lyaf3QLg4",
        "Trained final_best weights",
    ),
    (
        "drive",
        "Predictions",
        "https://drive.google.com/drive/folders/1QPXkZg_5seftJ6oPjMGSMu1D4Ab7R3zW",
        "Per-sample JSONL outputs",
    ),
    (
        "drive",
        "Deliverables",
        "https://drive.google.com/drive/folders/19UzPOMqwNBaN_DNHEVwIqnGGlkf_hxMe",
        "Slides and demo video",
    ),
]

# Scientific best-value (lowest metric) highlight specification keyed by table block id
COLUMN_MIN_BLOCKS: dict[str, set[str]] = {
    "training": {"Best val_mini WER (%)"},
    "nshot": {
        "Test 1 WER (%)",
        "Test 1 CER (%)",
        "Test 2 WER (%)",
        "Test 3 WER (%)",
        "Test 4 WER (%)",
    },
    "seen_unseen": {
        "Seen (n=385) WER [95% CI]",
        "Unseen (n=2,099) WER [95% CI]",
        "All (n=2,484) WER [95% CI]",
        "Unseen - Seen (pp)",
    },
    "headline": {
        "Test 1 WER (%)",
        "Test 2 WER (%)",
        "Test 3 WER (%)",
        "Test 4 WER (%)",
    },
    "decoding": {
        "T1 Greedy (%)",
        "T1 Beam-5 (%)",
        "T2 Greedy (%)",
        "T2 Beam-5 (%)",
    },
    "errors_t1": {"Sub (%)", "Del (%)", "Ins (%)", "Total WER (%)"},
    "latency": {"Mean (s)", "Median (s)", "p95 (s)", "RTF"},
}

ROW_MIN_BLOCKS: set[str] = {"casablanca", "casablanca_all"}

_BEGIN_MARKER_RE = re.compile(r"^<!--\s*BEGIN:([a-zA-Z0-9_]+)\s*-->$")
_END_MARKER_RE = re.compile(r"^<!--\s*END:([a-zA-Z0-9_]+)\s*-->$")
_RAW_HTML_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_FOOTNOTE_RE = re.compile(r"\[\^[^\]]+\]")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
_INLINE_TOKEN_RE = re.compile(r"(`[^`]+`|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*|\*[^*]+\*)")
_LEADING_FLOAT_RE = re.compile(r"^[+\-]?(\d+(?:\.\d+)?)")


def register_dejavu_fonts() -> None:
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    fonts = {
        "DejaVuSerif": "DejaVuSerif.ttf",
        "DejaVuSerif-Bold": "DejaVuSerif-Bold.ttf",
        "DejaVuSerif-Italic": "DejaVuSerif-Italic.ttf",
        "DejaVuSerif-BoldItalic": "DejaVuSerif-BoldItalic.ttf",
        "DejaVuSans": "DejaVuSans.ttf",
        "DejaVuSans-Bold": "DejaVuSans-Bold.ttf",
        "DejaVuSans-Oblique": "DejaVuSans-Oblique.ttf",
        "DejaVuSans-BoldOblique": "DejaVuSans-BoldOblique.ttf",
        "DejaVuSansMono": "DejaVuSansMono.ttf",
        "DejaVuSansMono-Bold": "DejaVuSansMono-Bold.ttf",
    }
    for name, fname in fonts.items():
        fpath = ttf_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Expected matplotlib bundled font missing: {fpath}")
        pdfmetrics.registerFont(TTFont(name, str(fpath)))

    registerFontFamily(
        "DejaVuSerif",
        normal="DejaVuSerif",
        bold="DejaVuSerif-Bold",
        italic="DejaVuSerif-Italic",
        boldItalic="DejaVuSerif-BoldItalic",
    )
    registerFontFamily(
        "DejaVuSans",
        normal="DejaVuSans",
        bold="DejaVuSans-Bold",
        italic="DejaVuSans-Oblique",
        boldItalic="DejaVuSans-BoldOblique",
    )
    registerFontFamily(
        "DejaVuSansMono",
        normal="DejaVuSansMono",
        bold="DejaVuSansMono-Bold",
    )
    # Prevent ReportLab from attaching non-embedded Helvetica to PDF page resources
    rl_config.canvas_basefontname = "DejaVuSerif"


def _draw_polygon(canv: rl_canvas.Canvas, pts: list[tuple[float, float]], fill: colors.Color) -> None:
    p = canv.beginPath()
    p.moveTo(pts[0][0], pts[0][1])
    for x, y in pts[1:]:
        p.lineTo(x, y)
    p.close()
    canv.setFillColor(fill)
    canv.drawPath(p, fill=1, stroke=0)


class _ClickableIconFlowable(Flowable):
    """Crisp pure-vector GitHub or Google Drive icon carrying a live clickable PDF /URI annotation."""

    def __init__(self, kind: str, url: str, size: float = 10.5) -> None:
        super().__init__()
        self._kind = kind
        self._url = url
        self.width = size
        self.height = size

    def draw(self) -> None:
        c = self.canv
        s = self.width / 16.0
        c.saveState()
        if self._kind == "github":
            # Dark slate circle + minimalist white Octocat silhouette
            c.setFillColor(colors.HexColor("#1E293B"))
            c.circle(8.0 * s, 8.0 * s, 7.6 * s, fill=1, stroke=0)
            c.setFillColor(colors.white)
            c.circle(8.0 * s, 9.2 * s, 3.6 * s, fill=1, stroke=0)
            _draw_polygon(c, [(4.8 * s, 11.2 * s), (5.2 * s, 13.7 * s), (7.2 * s, 12.2 * s)], colors.white)
            _draw_polygon(c, [(11.2 * s, 11.2 * s), (10.8 * s, 13.7 * s), (8.8 * s, 12.2 * s)], colors.white)
            _draw_polygon(
                c,
                [(5.4 * s, 2.0 * s), (10.6 * s, 2.0 * s), (10.2 * s, 6.2 * s), (5.8 * s, 6.2 * s)],
                colors.white,
            )
            _draw_polygon(
                c,
                [
                    (3.2 * s, 5.5 * s),
                    (4.4 * s, 4.7 * s),
                    (5.8 * s, 4.5 * s),
                    (5.6 * s, 3.5 * s),
                    (3.8 * s, 4.1 * s),
                ],
                colors.white,
            )
        else:
            # Minimalist 3-ribbon Google Drive triangle
            _draw_polygon(
                c,
                [(5.6 * s, 14.2 * s), (8.4 * s, 9.4 * s), (3.7 * s, 1.5 * s), (1.0 * s, 6.2 * s)],
                colors.HexColor("#0F9D58"),
            )
            _draw_polygon(
                c,
                [(5.6 * s, 14.2 * s), (10.4 * s, 14.2 * s), (15.0 * s, 6.2 * s), (10.2 * s, 6.2 * s)],
                colors.HexColor("#F4B400"),
            )
            _draw_polygon(
                c,
                [(3.7 * s, 1.5 * s), (12.3 * s, 1.5 * s), (15.0 * s, 6.2 * s), (6.4 * s, 6.2 * s)],
                colors.HexColor("#2563EB"),
            )
            _draw_polygon(
                c,
                [(8.0 * s, 9.4 * s), (6.4 * s, 6.2 * s), (9.6 * s, 6.2 * s)],
                colors.white,
            )
        c.restoreState()
        c.linkURL(self._url, (0, 0, self.width, self.height), relative=1)


def _rewrite_url(url: str, src_dir: Path) -> str:
    url = url.strip()
    if url.startswith(("http://", "https://", "mailto:")):
        return url
    resolved = (src_dir / url).resolve()
    try:
        rel = resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = url.lstrip("./")
    return GITHUB_BLOB_BASE + rel


def render_inline_markup(text: str, src_dir: Path, *, code_size: float = 8.2) -> str:
    """Convert restricted inline Markdown (**bold**, *italic*, `code`, [text](url)) to ReportLab XML."""
    parts: list[str] = []
    pos = 0
    for m in _INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            parts.append(xml_escape(text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            inner = xml_escape(tok[1:-1])
            parts.append(f'<font name="DejaVuSansMono" size="{code_size:g}">{inner}</font>')
        elif tok.startswith("**") and tok.endswith("**"):
            inner = render_inline_markup(tok[2:-2], src_dir, code_size=code_size)
            parts.append(f"<b>{inner}</b>")
        elif tok.startswith("*") and tok.endswith("*"):
            inner = render_inline_markup(tok[1:-1], src_dir, code_size=code_size)
            parts.append(f"<i>{inner}</i>")
        elif tok.startswith("["):
            split_idx = tok.index("](")
            lbl = xml_escape(tok[1:split_idx])
            raw_url = tok[split_idx + 2 : -1]
            href = xml_escape(_rewrite_url(raw_url, src_dir), {'"': "&quot;"})
            parts.append(f'<link href="{href}" color="{COLOR_LINK}"><u>{lbl}</u></link>')
        pos = m.end()
    if pos < len(text):
        parts.append(xml_escape(text[pos:]))
    return "".join(parts)


def make_styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle(
            "Title",
            fontName="DejaVuSans-Bold",
            fontSize=17.0,
            leading=21.0,
            textColor=COLOR_ACCENT,
            spaceAfter=3.5,
        ),
        "meta": ParagraphStyle(
            "Meta",
            fontName="DejaVuSans",
            fontSize=8.6,
            leading=11.5,
            textColor=COLOR_BODY,
            spaceAfter=1.0,
        ),
        "team_label": ParagraphStyle(
            "TeamLabel",
            fontName="DejaVuSans-Bold",
            fontSize=8.4,
            leading=11.0,
            textColor=COLOR_ACCENT,
            spaceBefore=2.0,
            spaceAfter=2.0,
        ),
        "team_cell": ParagraphStyle(
            "TeamCell",
            fontName="DejaVuSans",
            fontSize=8.3,
            leading=10.8,
            textColor=COLOR_BODY,
        ),
        "h1": ParagraphStyle(
            "H1",
            fontName="DejaVuSans-Bold",
            fontSize=12.6,
            leading=15.6,
            textColor=COLOR_ACCENT,
            spaceBefore=8.5,
            spaceAfter=3.0,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            fontName="DejaVuSans-Bold",
            fontSize=10.3,
            leading=13.0,
            textColor=COLOR_ACCENT,
            spaceBefore=7.0,
            spaceAfter=2.2,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3",
            fontName="DejaVuSans-Bold",
            fontSize=9.3,
            leading=12.0,
            textColor=COLOR_BODY,
            spaceBefore=5.5,
            spaceAfter=2.0,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            fontName="DejaVuSerif",
            fontSize=9.1,
            leading=12.5,
            textColor=COLOR_BODY,
            spaceAfter=3.8,
        ),
        "list_item": ParagraphStyle(
            "ListItem",
            fontName="DejaVuSerif",
            fontSize=8.9,
            leading=12.2,
            textColor=COLOR_BODY,
            spaceAfter=1.8,
        ),
        "caption": ParagraphStyle(
            "Caption",
            fontName="DejaVuSans-Oblique",
            fontSize=7.9,
            leading=10.2,
            textColor=COLOR_CAPTION,
            spaceBefore=2.0,
            spaceAfter=4.5,
        ),
        "source": ParagraphStyle(
            "Source",
            fontName="DejaVuSans",
            fontSize=7.5,
            leading=9.6,
            textColor=COLOR_CAPTION,
            spaceBefore=1.8,
            spaceAfter=4.5,
        ),
        "link_cell": ParagraphStyle(
            "LinkCell",
            fontName="DejaVuSans",
            fontSize=8.0,
            leading=10.6,
            textColor=COLOR_BODY,
        ),
    }


def _plain_text(s: str) -> str:
    s_clean = re.sub(r"`|\*\*|\*", "", s)
    s_clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s_clean)
    return s_clean.strip()


def _parse_leading_float(cell: str) -> float | None:
    cleaned = _plain_text(cell).replace(",", "")
    if not cleaned or cleaned in ("–", "-", "N/A"):
        return None
    m = _LEADING_FLOAT_RE.match(cleaned)
    if not m:
        return None
    try:
        return float(cleaned[: m.end()])
    except ValueError:
        return None


def _find_best_cells(
    headers: list[str],
    rows: list[list[str]],
    block_id: str | None,
) -> set[tuple[int, int]]:
    """Return (row_idx_0based_body, col_idx) cells holding the winning (lowest) metric."""
    best: set[tuple[int, int]] = set()
    if not block_id or len(rows) < 2:
        return best

    if block_id in COLUMN_MIN_BLOCKS:
        target_cols = COLUMN_MIN_BLOCKS[block_id]
        for c_idx, hdr in enumerate(headers):
            if _plain_text(hdr) not in target_cols:
                continue
            vals: list[tuple[int, float]] = []
            for r_idx, r in enumerate(rows):
                if c_idx < len(r):
                    v = _parse_leading_float(r[c_idx])
                    if v is not None:
                        vals.append((r_idx, v))
            if len(vals) < 2:
                continue
            min_v = min(v for _, v in vals)
            for r_idx, v in vals:
                if abs(v - min_v) <= 1e-9:
                    best.add((r_idx, c_idx))

    elif block_id in ROW_MIN_BLOCKS:
        # Row-wise minimum across all model columns (columns 1..N-1)
        for r_idx, r in enumerate(rows):
            vals = []
            for c_idx in range(1, min(len(headers), len(r))):
                v = _parse_leading_float(r[c_idx])
                if v is not None:
                    vals.append((c_idx, v))
            if len(vals) < 2:
                continue
            min_v = min(v for _, v in vals)
            for c_idx, v in vals:
                if abs(v - min_v) <= 1e-9:
                    best.add((r_idx, c_idx))

    return best


def _build_booktabs_table(
    headers: list[str],
    alignments: list[str],
    rows: list[list[str]],
    src_dir: Path,
    *,
    block_id: str | None = None,
) -> Table:
    ncols = len(headers)
    is_long = len(rows) > 25
    if ncols >= 9:
        font_sz = 6.3 if is_long else 6.8
        lead_sz = 7.5 if is_long else 8.3
        pad_lr = 2.0
        pad_tb = 0.85 if is_long else 1.5
    elif ncols >= 7:
        font_sz = 7.1
        lead_sz = 8.7
        pad_lr = 2.6
        pad_tb = 1.4
    else:
        font_sz = 7.7
        lead_sz = 9.5
        pad_lr = 3.6
        pad_tb = 1.6

    align_map = {"l": TA_LEFT, "r": TA_RIGHT, "c": TA_CENTER}
    hdr_styles = [
        ParagraphStyle(
            f"TH_{i}",
            fontName="DejaVuSans-Bold",
            fontSize=font_sz,
            leading=lead_sz,
            textColor=COLOR_ACCENT,
            alignment=align_map[a],
        )
        for i, a in enumerate(alignments)
    ]
    cell_styles = [
        ParagraphStyle(
            f"TD_{i}",
            fontName="DejaVuSans",
            fontSize=font_sz,
            leading=lead_sz,
            textColor=COLOR_BODY,
            alignment=align_map[a],
        )
        for i, a in enumerate(alignments)
    ]
    best_styles = [
        ParagraphStyle(
            f"TDB_{i}",
            fontName="DejaVuSans-Bold",
            fontSize=font_sz,
            leading=lead_sz,
            textColor=COLOR_BEST_FG,
            alignment=align_map[a],
        )
        for i, a in enumerate(alignments)
    ]

    best_cells = _find_best_cells(headers, rows, block_id)

    # Measure natural & minimum widths with real DejaVuSans metrics so model names & numbers stay on 1 line
    min_widths: list[float] = []
    natural_widths: list[float] = []
    for c_idx in range(ncols):
        hdr_txt = _plain_text(headers[c_idx])
        hdr_words = hdr_txt.split() or [hdr_txt]
        min_w = max(pdfmetrics.stringWidth(w, "DejaVuSans-Bold", font_sz) for w in hdr_words)
        nat_w = pdfmetrics.stringWidth(hdr_txt, "DejaVuSans-Bold", font_sz)
        is_model_col = hdr_txt in ("Model", "Country", "Test Set", "Dimension", "Manifest Group", "Run")
        for r_idx, r in enumerate(rows):
            if c_idx < len(r):
                cell_txt = _plain_text(r[c_idx])
                f_name = "DejaVuSans-Bold" if (r_idx, c_idx) in best_cells else "DejaVuSans"
                cell_w = pdfmetrics.stringWidth(cell_txt, f_name, font_sz)
                nat_w = max(nat_w, cell_w)
                # Keep model labels (e.g. "Whisper-small 16h", "Whisper-small Full") & short cells unbroken
                if (is_model_col and len(cell_txt) <= 22) or len(cell_txt) <= 16:
                    min_w = max(min_w, cell_w)
                else:
                    for tok in cell_txt.split() or [cell_txt]:
                        min_w = max(min_w, pdfmetrics.stringWidth(tok, f_name, font_sz))
        pad_total = 2.0 * pad_lr + 3.2
        min_widths.append(min_w + pad_total)
        natural_widths.append(nat_w + pad_total)

    sum_nat = sum(natural_widths)
    if sum_nat <= TEXT_WIDTH:
        extra = TEXT_WIDTH - sum_nat
        col_widths = [w + extra * (w / sum_nat) for w in natural_widths]
    else:
        sum_min = sum(min_widths)
        if sum_min >= TEXT_WIDTH:
            scale = TEXT_WIDTH / sum_min
            col_widths = [w * scale for w in min_widths]
        else:
            surplus_budget = TEXT_WIDTH - sum_min
            excesses = [max(0.0, nat - mn) for nat, mn in zip(natural_widths, min_widths)]
            sum_exc = sum(excesses) or 1.0
            col_widths = [mn + surplus_budget * (exc / sum_exc) for mn, exc in zip(min_widths, excesses)]

    table_data: list[list[Paragraph]] = [
        [
            Paragraph(render_inline_markup(h, src_dir, code_size=font_sz - 0.2), hdr_styles[i])
            for i, h in enumerate(headers)
        ]
    ]
    for r_idx, r in enumerate(rows):
        padded = r + [""] * (ncols - len(r))
        row_cells: list[Paragraph] = []
        for c_idx in range(ncols):
            style = best_styles[c_idx] if (r_idx, c_idx) in best_cells else cell_styles[c_idx]
            row_cells.append(
                Paragraph(render_inline_markup(padded[c_idx], src_dir, code_size=font_sz - 0.2), style)
            )
        table_data.append(row_cells)

    style_cmds: list[Any] = [
        ("FONTNAME", (0, 0), (-1, -1), "DejaVuSans"),
        ("BACKGROUND", (0, 0), (-1, 0), COLOR_TBL_HEADER_BG),
        ("LINEABOVE", (0, 0), (-1, 0), 0.85, COLOR_ACCENT),
        ("LINEBELOW", (0, 0), (-1, 0), 0.55, COLOR_ACCENT),
        ("LINEBELOW", (0, -1), (-1, -1), 0.85, COLOR_ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_lr),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_lr),
        ("TOPPADDING", (0, 0), (-1, 0), 2.8 if is_long else 3.4),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2.8 if is_long else 3.4),
        ("TOPPADDING", (0, 1), (-1, -1), pad_tb),
        ("BOTTOMPADDING", (0, 1), (-1, -1), pad_tb),
    ]

    # Alternating subtle row tint + thin horizontal dividers
    for r_idx in range(len(rows)):
        tbl_r = r_idx + 1
        if r_idx % 2 == 1:
            style_cmds.append(("BACKGROUND", (0, tbl_r), (-1, tbl_r), COLOR_TBL_ROW_ALT))
        if r_idx < len(rows) - 1:
            style_cmds.append(("LINEBELOW", (0, tbl_r), (-1, tbl_r), 0.35, COLOR_TBL_DIVIDER))

    # Subtle soft-mint background for best-value cells (overrides alternating tint cleanly)
    for r_idx, c_idx in sorted(best_cells):
        tbl_r = r_idx + 1
        style_cmds.append(("BACKGROUND", (c_idx, tbl_r), (c_idx, tbl_r), COLOR_BEST_BG))

    tbl = Table(table_data, colWidths=col_widths, repeatRows=1, splitByRow=1)
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _build_team_members_block(
    members: list[str],
    styles: dict[str, ParagraphStyle],
    src_dir: Path,
) -> Table:
    """Clean 2-column Team Members card with explicit student IDs."""
    rows: list[list[Paragraph]] = []
    padded = list(members)
    if len(padded) % 2 == 1:
        padded.append("")
    for idx in range(0, len(padded), 2):
        left_txt = f"•  {padded[idx]}" if padded[idx] else ""
        right_txt = f"•  {padded[idx + 1]}" if padded[idx + 1] else ""
        rows.append(
            [
                Paragraph(render_inline_markup(left_txt, src_dir, code_size=8.0), styles["team_cell"]),
                Paragraph(render_inline_markup(right_txt, src_dir, code_size=8.0), styles["team_cell"]),
            ]
        )
    tbl = Table(rows, colWidths=[TEXT_WIDTH * 0.5, TEXT_WIDTH * 0.5])
    tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "DejaVuSans"),
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_CARD_BG),
                ("LINEABOVE", (0, 0), (-1, 0), 0.5, COLOR_RULE_LIGHT),
                ("LINEBELOW", (0, -1), (-1, -1), 0.5, COLOR_RULE_LIGHT),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def _build_resource_links_block(styles: dict[str, ParagraphStyle], src_dir: Path) -> Table:
    """Two-column resource links table with clickable GitHub & Google Drive vector icons."""
    icon_col = 14.0
    text_col = (TEXT_WIDTH - 2 * icon_col) / 2.0
    pairs = [
        (BRIEF_LINKS[0], BRIEF_LINKS[1]),
        (BRIEF_LINKS[2], BRIEF_LINKS[3]),
        (BRIEF_LINKS[4], None),
    ]
    rows: list[list[Any]] = []
    for left, right in pairs:
        l_kind, l_lbl, l_url, l_desc = left
        l_icon = _ClickableIconFlowable(l_kind, l_url, size=10.0)
        l_p = Paragraph(
            render_inline_markup(f"[{l_lbl}]({l_url}) — {l_desc}", src_dir, code_size=7.8),
            styles["link_cell"],
        )
        if right is not None:
            r_kind, r_lbl, r_url, r_desc = right
            r_icon = _ClickableIconFlowable(r_kind, r_url, size=10.0)
            r_p = Paragraph(
                render_inline_markup(f"[{r_lbl}]({r_url}) — {r_desc}", src_dir, code_size=7.8),
                styles["link_cell"],
            )
        else:
            r_icon = Spacer(1, 1)
            r_p = Paragraph("", styles["link_cell"])
        rows.append([l_icon, l_p, r_icon, r_p])

    tbl = Table(rows, colWidths=[icon_col, text_col, icon_col, text_col])
    tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "DejaVuSans"),
                ("LINEABOVE", (0, 0), (-1, 0), 0.5, COLOR_RULE_LIGHT),
                ("LINEBELOW", (0, -1), (-1, -1), 0.5, COLOR_RULE_LIGHT),
                ("LEFTPADDING", (0, 0), (-1, -1), 1.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def _parse_pipe_row(line: str) -> list[str]:
    stripped = line.strip().removeprefix("|").removesuffix("|")
    return [cell.strip() for cell in stripped.split("|")]


def _parse_alignments(sep_line: str) -> list[str]:
    cells = _parse_pipe_row(sep_line)
    out: list[str] = []
    for c in cells:
        if c.startswith(":") and c.endswith(":"):
            out.append("c")
        elif c.endswith(":"):
            out.append("r")
        else:
            out.append("l")
    return out


class _ReportDocTemplate(SimpleDocTemplate):
    """SimpleDocTemplate that records H1/H2 PDF bookmarks automatically."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._bm_counter = 0

    def afterFlowable(self, flowable: Any) -> None:
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            if style_name in ("H1", "H2"):
                self._bm_counter += 1
                key = f"sec_{self._bm_counter}"
                title = flowable.getPlainText()
                level = 0 if style_name == "H1" else 1
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(title, key, level=level, closed=False)


class _DeterministicFooterCanvas(rl_canvas.Canvas):
    """Two-pass canvas adding minimalist footer (short title left, page N / M right) + fixed metadata."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total_pages)
            super().showPage()
        # Lock PDF info timestamps for byte-identical SHA-256 across rebuilds
        info = self._doc.info
        info.creationDate = "D:20261219120000+02'00'"
        info.modDate = "D:20261219120000+02'00'"
        super().save()

    def _draw_footer(self, total_pages: int) -> None:
        self.saveState()
        y_rule = MARGIN_BOTTOM - 6 * mm
        self.setStrokeColor(COLOR_ACCENT)
        self.setLineWidth(0.5)
        self.line(MARGIN_LR, y_rule, A4[0] - MARGIN_LR, y_rule)

        self.setFont("DejaVuSans", 8.0)
        self.setFillColor(COLOR_FOOTER)
        self.drawString(
            MARGIN_LR,
            y_rule - 3.8 * mm,
            "Arabic ASR Phase 2 — N-Shot Whisper-small vs ArTST",
        )
        self.drawRightString(
            A4[0] - MARGIN_LR,
            y_rule - 3.8 * mm,
            f"Page {self._pageNumber} of {total_pages}",
        )
        self.restoreState()


def parse_markdown_to_story(md_path: Path, styles: dict[str, ParagraphStyle]) -> list[Any]:
    """Parse restricted Markdown strictly per DOCS_PLAN §6 and build Platypus flowables."""
    raw_text = md_path.read_text(encoding="utf-8")
    src_dir = md_path.parent

    if _ARABIC_RE.search(raw_text):
        raise ValueError(f"Arabic glyphs detected in {md_path}; PDF input must be English-only (§1).")
    if _FOOTNOTE_RE.search(raw_text):
        raise ValueError(f"Markdown footnote syntax detected in {md_path} (unsupported per §6).")

    lines = raw_text.splitlines()
    story: list[Any] = []
    i = 0
    n = len(lines)
    title_done = False
    meta_done = False
    current_block_id: str | None = None
    in_repro_section = False

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        m_begin = _BEGIN_MARKER_RE.match(stripped)
        if m_begin:
            current_block_id = m_begin.group(1)
            i += 1
            continue
        if _END_MARKER_RE.match(stripped):
            current_block_id = None
            i += 1
            continue

        # Reject raw HTML outside fenced code blocks
        if not stripped.startswith("```") and _RAW_HTML_RE.search(stripped):
            raise ValueError(f"Unsupported raw HTML on line {i + 1}: {stripped!r}")

        # Skip any fenced CLI code blocks in PDF (keep CLI commands in README.md)
        if stripped.startswith("```"):
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                i += 1
            i += 1
            continue

        # Document title (# ...) + Course/Institution/Date + Team Members + Clickable Icon Links
        if stripped.startswith("# ") and not title_done:
            title_text = stripped[2:].strip()
            story.append(Paragraph(render_inline_markup(title_text, src_dir), styles["title"]))
            story.append(
                HRFlowable(width="100%", thickness=1.0, color=COLOR_ACCENT, spaceBefore=1.5, spaceAfter=4.5)
            )
            title_done = True
            i += 1
            while i < n and not lines[i].strip():
                i += 1
            while i < n and lines[i].strip().startswith("**") and not lines[i].strip().startswith("**Team Members"):
                meta_line = lines[i].strip().rstrip(" ")
                story.append(Paragraph(render_inline_markup(meta_line, src_dir), styles["meta"]))
                i += 1
            while i < n and not lines[i].strip():
                i += 1
            # Parse **Team Members:** bullet list into crisp 2-column card
            if i < n and lines[i].strip().startswith("**Team Members"):
                story.append(Paragraph("Team Members", styles["team_label"]))
                i += 1
                members: list[str] = []
                while i < n and lines[i].strip().startswith("- "):
                    members.append(lines[i].strip()[2:].strip())
                    i += 1
                if members:
                    story.append(_build_team_members_block(members, styles, src_dir))
            story.append(Spacer(1, 4))
            story.append(_build_resource_links_block(styles, src_dir))
            story.append(Spacer(1, 5))
            meta_done = True
            continue

        # Headings (##, ###, ####)
        if stripped.startswith("## "):
            heading_txt = stripped[3:].strip()
            in_repro_section = heading_txt.startswith("8. Reproducibility")
            # Start Appendix A cleanly on its own page so all 64 rows sit unsplit on one page
            if heading_txt.startswith("Appendix A"):
                story.append(PageBreak())
            else:
                story.append(CondPageBreak(64))
            story.append(Paragraph(render_inline_markup(heading_txt, src_dir), styles["h1"]))
            i += 1
            continue
        if stripped.startswith("### "):
            story.append(CondPageBreak(62))
            story.append(Paragraph(render_inline_markup(stripped[4:].strip(), src_dir), styles["h2"]))
            i += 1
            continue
        if stripped.startswith("#### "):
            story.append(CondPageBreak(60))
            story.append(Paragraph(render_inline_markup(stripped[5:].strip(), src_dir), styles["h3"]))
            i += 1
            continue

        # Horizontal rule
        if stripped in ("---", "***"):
            story.append(HRFlowable(width="100%", thickness=0.5, color=COLOR_RULE_LIGHT, spaceBefore=3, spaceAfter=5))
            i += 1
            continue

        # Image + optional caption on next non-blank line
        img_match = _IMAGE_RE.match(stripped)
        if img_match:
            _alt, rel_path = img_match.groups()
            img_path = (src_dir / rel_path).resolve()
            if not img_path.exists():
                raise FileNotFoundError(f"Image not found: {img_path} (from {rel_path})")
            with PILImage.open(img_path) as pil_im:
                px_w, px_h = pil_im.size
            disp_w = TEXT_WIDTH * 0.96
            disp_h = disp_w * (px_h / float(px_w))
            max_h = 112 * mm
            if disp_h > max_h:
                scale = max_h / disp_h
                disp_h = max_h
                disp_w = disp_w * scale
            img_flow = Image(str(img_path), width=disp_w, height=disp_h)
            img_flow.hAlign = "CENTER"
            i += 1
            while i < n and not lines[i].strip():
                i += 1
            group: list[Any] = [Spacer(1, 2), img_flow]
            if i < n and lines[i].strip().startswith("*") and lines[i].strip().endswith("*"):
                cap_raw = lines[i].strip()[1:-1]
                group.append(
                    Paragraph(render_inline_markup(cap_raw, src_dir, code_size=7.6), styles["caption"])
                )
                i += 1
            else:
                group.append(Spacer(1, 5))
            story.append(KeepTogether(group))
            continue

        # Pipe table — wrap every table fitting on one page (<= 25 rows) + Source line in KeepTogether
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|") and "---" in lines[i + 1]:
            headers = _parse_pipe_row(lines[i])
            aligns = _parse_alignments(lines[i + 1])
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_parse_pipe_row(lines[i]))
                i += 1
            tbl = _build_booktabs_table(headers, aligns, rows, src_dir, block_id=current_block_id)
            src_flow = None
            j = i
            while j < n and not lines[j].strip():
                j += 1
            if j < n and lines[j].strip().startswith("Source:"):
                src_flow = Paragraph(
                    render_inline_markup(lines[j].strip(), src_dir, code_size=7.3),
                    styles["source"],
                )
                i = j + 1
            if len(rows) <= 25:
                bundle: list[Any] = [Spacer(1, 2.5), tbl]
                bundle.append(src_flow if src_flow is not None else Spacer(1, 4))
                story.append(KeepTogether(bundle))
            else:
                story.append(Spacer(1, 2.5))
                story.append(tbl)
                story.append(src_flow if src_flow is not None else Spacer(1, 4))
            continue

        # Section 8 artifact links line -> render with matching clickable GitHub & Google Drive vector icons
        if in_repro_section and stripped.startswith("- [GitHub repository]"):
            story.append(Spacer(1, 2))
            story.append(KeepTogether([_build_resource_links_block(styles, src_dir), Spacer(1, 4)]))
            i += 1
            continue

        # Flat bullet list (- ...)
        if stripped.startswith("- "):
            items: list[ListItem] = []
            while i < n:
                cur = lines[i]
                if cur.startswith("  ") and cur.lstrip().startswith(("- ", "* ", "1.")):
                    raise ValueError(f"Nested list detected on line {i + 1} (disallowed per §6).")
                if not cur.strip().startswith("- "):
                    break
                item_txt = cur.strip()[2:].strip()
                items.append(
                    ListItem(
                        Paragraph(render_inline_markup(item_txt, src_dir), styles["list_item"]),
                        leftIndent=14,
                    )
                )
                i += 1
            story.append(
                ListFlowable(
                    items,
                    bulletType="bullet",
                    start="bulletchar",
                    bulletFontName="DejaVuSans",
                    bulletFontSize=8.2,
                    bulletColor=COLOR_ACCENT,
                    spaceBefore=1.5,
                    spaceAfter=4,
                )
            )
            continue

        # Flat numbered list (1. ...)
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n:
                cur = lines[i]
                if cur.startswith("  ") and cur.lstrip().startswith(("- ", "* ")):
                    raise ValueError(f"Nested list detected on line {i + 1} (disallowed per §6).")
                m_num = re.match(r"^\d+\.\s+(.*)$", cur.strip())
                if not m_num:
                    break
                items.append(
                    ListItem(
                        Paragraph(render_inline_markup(m_num.group(1), src_dir), styles["list_item"]),
                        leftIndent=16,
                    )
                )
                i += 1
            story.append(
                ListFlowable(
                    items,
                    bulletType="1",
                    bulletFontName="DejaVuSans-Bold",
                    bulletFontSize=8.2,
                    bulletColor=COLOR_ACCENT,
                    spaceBefore=1.5,
                    spaceAfter=4,
                )
            )
            continue

        # Source line outside table
        if stripped.startswith("Source:"):
            story.append(
                Paragraph(render_inline_markup(stripped, src_dir, code_size=7.3), styles["source"])
            )
            i += 1
            continue

        # Regular paragraph (merge consecutive plain lines)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or _BEGIN_MARKER_RE.match(nxt)
                or _END_MARKER_RE.match(nxt)
                or nxt.startswith(("#", "|", "```", "- ", "---", "***", "![", "Source:"))
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            if _RAW_HTML_RE.search(nxt):
                raise ValueError(f"Unsupported raw HTML on line {i + 1}: {nxt!r}")
            para_lines.append(nxt)
            i += 1
        para_text = " ".join(para_lines)
        style_key = "body" if meta_done else "meta"
        story.append(Paragraph(render_inline_markup(para_text, src_dir), styles[style_key]))

    return story


def build_pdf(src_md: Path, out_pdf: Path) -> str:
    """Build deterministic PDF from ``src_md`` to ``out_pdf`` and return its SHA-256 hex digest."""
    register_dejavu_fonts()
    styles = make_styles()
    story = parse_markdown_to_story(src_md, styles)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = _ReportDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=MARGIN_LR,
        rightMargin=MARGIN_LR,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM,
        title="Arabic ASR on Common Voice 18: N-Shot Whisper-small vs ArTST",
        author="Abanoub Soliman Naeim, Yousef Ibrahim Saad, Begad Mohamed Hamdy, Adham Zakaria Mohamed",
        subject="Speech Recognition System — Phase 2 Technical Report (Alexandria University)",
        invariant=1,
    )
    doc.build(story, canvasmaker=_DeterministicFooterCanvas)
    return hashlib.sha256(out_pdf.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic Phase 2 Technical Report PDF.")
    parser.add_argument("--src", type=str, default="docs/TECHNICAL_REPORT.md")
    parser.add_argument("--out", type=str, default="docs/Phase2_Technical_Report.pdf")
    args = parser.parse_args(argv)

    sha = build_pdf(Path(args.src), Path(args.out))
    print(f"Built {args.out} (SHA-256: {sha})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Programmatic PDF verification for docs/Phase2_Technical_Report.pdf (DOCS_PLAN.md Gates D5-D7).

Checks:
- Deterministic SHA-256 across two independent builds (D5)
- Embedded TrueType fonts (DejaVu Serif/Sans/Mono) and PDF metadata (D5)
- Extraction of every /URI annotation via pypdf (/Annots -> /A -> /URI) + blue (#1D4ED8) styling check (D6)
- Optional live HTTP reachability check (`--check-urls`) verifying 200/302 and no Google login redirect (D6)
- Page rendering to PNG via pypdfium2 at 130 dpi (`--render`) + page-fill coverage check (D6)
- Extracted PDF text consistency against results/comparison/all_metrics.csv (D7)
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import requests
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.build_report_pdf import build_pdf

EXPECTED_MIN_URIS: tuple[str, ...] = (
    "https://github.com/Eng-Abanoub-Soliman/Arabic_ASR_N-Shot-vs-ArTST",
    "https://drive.google.com/drive/folders/14P2nQYOCPEHj9o39mOj2wJ2-1YTlWlDN",
    "https://drive.google.com/drive/folders/1NHv9SS98zd40RFqsNnm3MF1Lyaf3QLg4",
    "https://drive.google.com/drive/folders/1QPXkZg_5seftJ6oPjMGSMu1D4Ab7R3zW",
    "https://drive.google.com/drive/folders/19UzPOMqwNBaN_DNHEVwIqnGGlkf_hxMe",
    "https://doi.org/10.21437/Interspeech.2023-1044",
    "https://aclanthology.org/2023.arabicnlp-1.5",
)


def extract_uris_and_check_style(reader: PdfReader) -> tuple[list[tuple[int, str]], list[str]]:
    uris: list[tuple[int, str]] = []
    style_errors: list[str] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        annots = page.get("/Annots") or []
        page_uris: list[str] = []
        for annot_ref in annots:
            annot = annot_ref.get_object()
            action = annot.get("/A")
            if action:
                action_obj = action.get_object()
                uri = action_obj.get("/URI")
                if uri:
                    uri_str = str(uri)
                    uris.append((page_idx, uri_str))
                    page_uris.append(uri_str)

        if page_uris:
            # Verify link colour (#1D4ED8 -> RGB .113725 .305882 .847059) fill (rg) and underline stroke (RG)
            stream_data = page.get_contents()
            raw_bytes = stream_data.get_data() if stream_data is not None else b""
            raw_txt = raw_bytes.decode("latin-1", errors="ignore")
            has_blue_fill = bool(re.search(r"0?\.113\d*\s+0?\.305\d*\s+0?\.847\d*\s+rg\b", raw_txt))
            has_blue_stroke = bool(re.search(r"0?\.113\d*\s+0?\.305\d*\s+0?\.847\d*\s+RG\b", raw_txt))
            if not has_blue_fill:
                style_errors.append(f"Page {page_idx}: link annotations present but #1D4ED8 blue fill (rg) not found")
            if not has_blue_stroke:
                style_errors.append(f"Page {page_idx}: link annotations present but #1D4ED8 underline stroke (RG) not found")

    return uris, style_errors


def check_embedded_fonts(reader: PdfReader) -> tuple[list[str], list[str]]:
    embedded: set[str] = set()
    not_embedded: set[str] = set()
    for page in reader.pages:
        resources = page.get("/Resources") or {}
        fonts = resources.get("/Font") or {}
        for f_ref in fonts.values():
            f_obj = f_ref.get_object()
            base = str(f_obj.get("/BaseFont", "unknown")).lstrip("/")
            desc = f_obj.get("/FontDescriptor")
            if desc is None and "/DescendantFonts" in f_obj:
                df = f_obj["/DescendantFonts"][0].get_object()
                desc = df.get("/FontDescriptor")
            if desc is not None:
                d_obj = desc.get_object()
                if any(k in d_obj for k in ("/FontFile", "/FontFile2", "/FontFile3")):
                    embedded.add(base)
                else:
                    not_embedded.add(base)
            else:
                not_embedded.add(base)
    return sorted(embedded), sorted(not_embedded)


def check_urls_reachable(unique_urls: list[str]) -> tuple[list[dict[str, str]], list[str]]:
    results: list[dict[str, str]] = []
    errors: list[str] = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ArabicASRPhase2DocVerifier/1.0)"}

    for url in unique_urls:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            resp = requests.get(url, allow_redirects=True, timeout=20, headers=headers)
            status = resp.status_code
            final_url = resp.url
            ok = status in (200, 302)
            if "drive.google.com" in url and "accounts.google.com" in final_url:
                ok = False
                errors.append(f"Drive link redirected to login (not public): {url} -> {final_url}")
            elif not ok:
                errors.append(f"URL returned HTTP {status}: {url} -> {final_url}")
            results.append({"url": url, "status": str(status), "final_url": final_url, "timestamp": ts})
        except requests.RequestException as exc:
            errors.append(f"URL request error for {url}: {exc}")
            results.append({"url": url, "status": "ERR", "final_url": str(exc), "timestamp": ts})

    return results, errors


def render_pages_and_check_fill(pdf_path: Path, out_dir: Path, dpi: int = 130) -> tuple[list[Path], list[float], list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0
    paths: list[Path] = []
    fills: list[float] = []
    errors: list[str] = []

    n_pages = len(doc)
    for idx in range(n_pages):
        page = doc[idx]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        out_p = out_dir / f"page_{idx + 1:02d}.png"
        pil_img.save(out_p)
        paths.append(out_p)

        # Estimate vertical content fill inside body margin box (24 mm top, 22 mm bottom, 25 mm L/R)
        arr = np.asarray(pil_img.convert("L"))
        h, w = arr.shape
        y0 = int(h * (24.0 / 297.0))
        y1 = int(h * (1.0 - 25.0 / 297.0))  # exclude footer rule
        x0 = int(w * (25.0 / 210.0))
        x1 = int(w * (1.0 - 25.0 / 210.0))
        body = arr[y0:y1, x0:x1]
        non_white_rows = np.where(np.min(body, axis=1) < 245)[0]
        if non_white_rows.size == 0:
            fill_pct = 0.0
            errors.append(f"Page {idx + 1}: empty page detected")
        else:
            span = (int(non_white_rows[-1]) - int(non_white_rows[0]) + 1) / float(body.shape[0])
            fill_pct = span * 100.0
            if idx < n_pages - 1 and fill_pct < 40.0:
                errors.append(f"Page {idx + 1}: fill {fill_pct:.1f}% < 40% minimum")
            elif idx == n_pages - 1 and fill_pct < 25.0:
                errors.append(f"Page {idx + 1} (last): fill {fill_pct:.1f}% < 25% minimum")
        fills.append(round(fill_pct, 1))
        page.close()
    doc.close()
    return paths, fills, errors


def check_pdf_text_consistency(reader: PdfReader) -> list[str]:
    full_text = "\n".join(p.extract_text() or "" for p in reader.pages)
    df = pd.read_csv(REPO_ROOT / "results" / "comparison" / "all_metrics.csv")
    g = df.loc[df["decoding_mode"] == "greedy"]
    errors: list[str] = []
    for model in ("whisper_small_0h", "whisper_small_full", "artst_zeroshot", "artst_full"):
        for tkey in ("test_1_cv18", "test_2_fleurs", "test_3_mgb3", "test_4_casablanca"):
            val = float(g.loc[(g["model_name"] == model) & (g["test_key"] == tkey), "wer"].iloc[0])
            needle = f"{val:.2f}"
            if needle not in full_text:
                errors.append(f"PDF text missing headline WER {needle} ({model}, {tkey})")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 2 Technical Report PDF (Gates D5-D7).")
    parser.add_argument("--pdf", type=str, default="docs/Phase2_Technical_Report.pdf")
    parser.add_argument("--src", type=str, default="docs/TECHNICAL_REPORT.md")
    parser.add_argument("--links", action="store_true", help="Verify /URI annotations and blue styling.")
    parser.add_argument("--check-urls", action="store_true", help="Check HTTP reachability of all /URI links.")
    parser.add_argument("--render", action="store_true", help="Render every PDF page to PNG and check fill.")
    parser.add_argument("--preview-dir", type=str, default="docs/_pdf_preview")
    parser.add_argument("--determinism", action="store_true", help="Verify identical SHA-256 across 2 rebuilds.")
    args = parser.parse_args(argv)

    pdf_path = Path(args.pdf)
    reader = PdfReader(str(pdf_path))
    errors: list[str] = []

    n_pages = len(reader.pages)
    meta = reader.metadata or {}
    print(f"PDF: {pdf_path} | Pages: {n_pages} | Size: {pdf_path.stat().st_size:,} bytes")
    print(f"Metadata: Title={meta.get('/Title')!r} | Author={meta.get('/Author')!r}")
    if not meta.get("/Title") or not meta.get("/Author"):
        errors.append("Missing PDF Title or Author metadata")
    if not (10 <= n_pages <= 14):
        errors.append(f"Page count {n_pages} outside Gate D5 target range [10, 14]")

    embedded, not_embedded = check_embedded_fonts(reader)
    print(f"Embedded fonts ({len(embedded)}): {embedded}")
    if not_embedded:
        errors.append(f"Non-embedded fonts found: {not_embedded}")

    if args.determinism:
        with tempfile.TemporaryDirectory() as td:
            sha1 = build_pdf(Path(args.src), Path(td) / "a.pdf")
            sha2 = build_pdf(Path(args.src), Path(td) / "b.pdf")
            print(f"Determinism SHA-256: {sha1}")
            if sha1 != sha2:
                errors.append(f"Non-deterministic PDF build: {sha1} != {sha2}")

    if args.links or args.check_urls:
        uris, style_errs = extract_uris_and_check_style(reader)
        unique_urls = sorted({u for _, u in uris})
        print(f"Extracted {len(uris)} /URI annotations ({len(unique_urls)} unique URLs):")
        for u in unique_urls:
            print(f"  - {u}")
        errors.extend(style_errs)
        for req in EXPECTED_MIN_URIS:
            if req not in unique_urls:
                errors.append(f"Missing required /URI annotation: {req}")

        if args.check_urls:
            url_res, url_errs = check_urls_reachable(unique_urls)
            print("URL reachability:")
            for r in url_res:
                print(f"  [{r['status']}] {r['url']} -> {r['final_url']} ({r['timestamp']})")
            errors.extend(url_errs)

    if args.render:
        paths, fills, fill_errs = render_pages_and_check_fill(pdf_path, Path(args.preview_dir))
        print(f"Rendered {len(paths)} PNGs to {args.preview_dir}: fills (%) = {fills}")
        errors.extend(fill_errs)

    cons_errs = check_pdf_text_consistency(reader)
    errors.extend(cons_errs)

    if errors:
        print("PDF VERIFICATION FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("verify_pdf.py: ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

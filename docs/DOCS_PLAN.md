# DOCS_PLAN.md — Final Documentation Deliverables (Phase 2)

**Deliverables:** `README.md` · `docs/TECHNICAL_REPORT.md` · `docs/Phase2_Technical_Report.pdf`
**Owner of this plan:** Planner. **Builders write the documents; the Reviewer applies §8.** No document is "done" until its gate passes.
**Dates:** drafted Sat 19 Dec 2026 · target PDF verified Sun 20 Dec 12:00 · results freeze (PHASE2_PLAN G8) Sun 13:00.

---

## 0. Findings from reading the results on disk (fix or work around BEFORE writing)

These came from reading `results/` directly. Each one changes what the documents may claim.

| # | Finding (source) | Required action |
| :-- | :-- | :-- |
| I1 | `figures/error_composition_test1.png` shows **Whisper 0h = 0.0 %**. `all_metrics.csv` stores `sub/del/ins = 0` and `n_ref_words = 0` for most Whisper rows, all beam rows and all Test 4 rows (missing data stored as zero). True Whisper-0h Test 1 S/D/I = 4,139 / 412 / 593 (in `seen_unseen_t1.csv`, group `all`). | **Blocker.** Fix the figure (§2, F1). Documents must print "–" for S/D/I whenever `n_ref_words == 0`, never `0`. |
| I2 | Whisper `train_summary.json`: `val_full_wer == best_val_mini_wer == train_probe_wer` in all six runs (e.g. 28.7941 for 1h). Same for `artst_full_lr2e5` (`val_full == probe`). Only `artst_full` has three distinct values (10.5184 / 10.7626 / 10.6875). | Do **not** cite `val_full_wer` or `train_probe_wer` for any run except `artst_full`. Cite `best_val_mini_wer` and `best_step`. Disclose in Limitations. |
| I3 | Zero-shot ArTST on Test 1: greedy **119.82 %** (11,841 insertions; 23.59 % of clips with WER > 100 %; 6.60 % of hypotheses > 3× reference length) vs beam-5 **80.79 %**. On FLEURS it is 17.76 %. | Report as measured, with `hallucination.csv`. State the cause as *not investigated*; offer hypotheses only as hypotheses. Never present 119.82 % as "ArTST's capability". |
| I4 | Test 3 has **2,466** clips (`all_metrics.csv`); `DATA_CONTRACT.md` says 2,467. | Use 2,466 and add one sentence: one clip dropped by the loader's validity filter (confirm in `dataset_builder.py` before wording it). |
| I5 | `artst_full_lr2e5` ran on an **A100 80 GB** (11.1 min, 269 samples/s); every other run on A100 40 GB (`artst_full` 32.4 min). | Compare only WER for the two LR runs; never compare their runtimes. |
| I6 | No `whisper_4h_noaug` or `whisper_1h_seed43/44` results exist in `results/whisper/`. | **No claim** about augmentation benefit or seed variance. List both as not run. |
| I7 | `all_metrics.csv:mean_latency` is batched (amortized) time (e.g. 0.0218 s for ArTST Full). Batch-1 latency is in `latency_*.json` (0.2197 s). | Use only `latency_*.json` for latency; label "batch 1, A100 40 GB, bf16, 100 Test-1 clips". |
| I8 | Figure legibility (viewed all 9 at native size): overlapping text in `nshot_curve_test1(.png/_unseen)`, `fairness_t1`, `latency_comparison` (value label on the title), `decoding_ablation_test1`; the dashed ArTST line in the N-shot plots implies intermediate points that do not exist. | Polish pass (§2, F2–F6). |
| I9 | `paired_tests.json` has Whisper-Full vs ArTST-Full for Tests 1–3 only (greedy). Test 1 Δ = +4.59 pp (95 % CI 3.80–5.34); Test 2 +13.88 (12.57–15.22); Test 3 +12.10 (10.21–14.57). Positive = Whisper worse. | Quote these CIs; for unseen/seen splits quote only point differences and say no paired CI was computed. |

### Verified fact sheet (the only numbers the prose may use; every table is generated, §3)
All WER values are percent, greedy unless stated, Test 1 unless stated. Source in brackets.

- **Splits** [`manifests_summary.json`]: train 28,407 clips / 32.396 h / **23** speakers; val 2,442 / 3.000 h / 62; Test 1 2,484 / 2.999 h / **642**; speaker overlap 0. Test 2 FLEURS 428 clips / 1.30 h; Test 3 MGB-3 2,466 / 5.18 h; Test 4 Casablanca 3,468 / 3.99 h (8 countries) [`all_metrics.csv`].
- **Prompt overlap** [`sentence_overlap.json`]: 385 of 2,484 Test-1 prompts (**15.50 %**, stored 15.4992) occur in the training set; val 563 of 2,442 (23.05 %).
- **Whisper-small N-shot, Test 1** [`all_metrics.csv`]: 0h 40.86 · 1h 31.86 · 2h 29.85 · 4h 27.33 · 8h 25.99 · 16h 22.32 · Full 19.57. WER decreased by 21.29 pp from 0h to Full, 9.00 pp from 0h to 1h, 2.75 pp from 16h to Full.
- **ArTST, Test 1**: 0-shot 119.82 (greedy) / 80.79 (beam-5); Full 14.98 (greedy) / 14.46 (beam-5) / 14.40 (beam-10).
- **Seen vs unseen prompts, Test 1** [`seen_unseen_t1.csv`] (385 seen / 2,099 unseen clips): Whisper Full 10.89 / 21.40; ArTST Full 10.43 / 15.94; Whisper 0h 33.62 / 42.39; ArTST 0-shot 107.37 / 122.44.
- **Cross-domain, greedy** [`headline_table.md`]: Test 2 — Whisper 0h 28.01, Full 31.44; ArTST 0-shot 17.76, Full 17.56. Test 3 — Whisper 0h 75.87, Full 73.08; ArTST 0-shot 80.70, Full 60.98. Test 4 — Whisper 0h 106.82, Full 86.23; ArTST 0-shot 293.28, Full 94.23. Fine-tuning Whisper on CV-18 *raised* Test 2 WER by 3.43 pp.
- **Training** [`train_summary.json`]: Whisper (A100 40 GB) wall-clock 8.8 / 9.1 / 11.4 / 14.6 / 22.6 / 42.7 min for 1h…Full; best `val_mini` WER 28.79 / 26.18 / 23.85 / 21.92 / 18.01 / 14.84; early stopping fired only for 8h. ArTST Full: 5,328 steps, 32.4 min, best step 5,100, `val_mini` 10.52 (LR 2e-5 alternative 12.04 → not selected, `selection.json`).
- **Fairness, Test 1, Whisper Full** [`fairness_t1.csv`]: female 15.24 (n = 389, 63 spk), male 19.85 (1,061, 218), unknown 21.11 (1,034, 399); female and male CIs overlap (12.66–18.28 vs 17.31–22.58). ArTST Full: 12.03 / 14.80 / 16.42. Age groups fifties (6 clips), sixties (14 clips, 1 speaker), nineties (1 clip) are flagged as too small.
- **Latency** [`latency_*.json`, batch 1]: Whisper Full 0.182 s (RTF 0.044), Whisper 0h 0.197 s, ArTST Full 0.220 s (RTF 0.053), ArTST 0-shot 0.509 s (p95 3.39 s); beam-5: Whisper Full 0.246 s, ArTST Full 0.277 s.

Mandatory disclosures (each must appear in README *and* report): **D5** HF `SpeechT5ForSpeechToText` trains with cross-entropy, whereas Paper 2's recipe uses CTC (fairseq) · **D6** `MBZUAI/artst_asr` is already fine-tuned on MGB-2, so "0-shot" means *no Common Voice training* · 23 training speakers · 15.50 % Test-1 prompt overlap (seen vs unseen numbers) · single training seed · Whisper-small (not large-v2 as in Paper 1) · Paper 1/Paper 2 published numbers are not comparable with ours.

---

## 1. Writing & visual rules (apply to all three documents)

**Voice.** Plain engineering prose: "we", past tense for what was done, one claim per sentence, numbers next to the claim. State uncertainty with the number ("19.57 %, 95 % CI 18.61–20.53").
**Metric wording.** Always "WER decreased/increased by X pp" or "fell from A % to B %". Never "accuracy improved". Relative change only when labelled "relative".
**Banned (checked by `verify_docs.py`):** emoji and symbols (✅ 🚀 ⚡), exclamation marks, "state-of-the-art", "cutting-edge", "seamless", "robust" (unless a measurement follows), "leverage", "delve", "comprehensive", "game-changing", "unlock", "in today's", "powerful", "revolutionary", "accuracy" (outside quoted source titles), shields.io badges, centred banners, KPI cards, callout boxes in the PDF.
**Emphasis.** At most one bold phrase per paragraph; no italics for decoration.
**Tables.** Right-aligned numerics, 2 decimals for WER/CER, units in the header, a source line under each table ("Source: `results/comparison/all_metrics.csv`").
**Arabic text.** Allowed in the Markdown files (GitHub renders it). The PDF contains **no Arabic glyphs** (no RTL shaping risk); describe examples in English.

**PDF visual spec**

| Element | Spec |
| :-- | :-- |
| Page | A4, white. Margins 25 mm left/right, 24 mm top, 22 mm bottom (text width 160 mm). Footer only: short title left, page number right, 8 pt grey `#6B7280`; thin slate rule above. |
| Fonts | DejaVu fonts bundled with matplotlib (already a dependency; located via `matplotlib.get_data_path()`), embedded as TrueType: **DejaVu Serif** body 10 pt / 14.5 pt leading; **DejaVu Sans** headings, tables 8.5 pt, captions 8.5 pt; **DejaVu Sans Mono** inline code 8.5 pt. |
| Colour | Body `#1F2328` (charcoal). One accent, muted slate-navy `#2F3E5C`, used only for headings and thin rules. Links `#1D4ED8`, underlined. Captions `#4B5563`. No fills, no dark title band, no coloured boxes. |
| Hierarchy | Title 20 pt bold (accent), a hairline rule, author lines 9.5 pt. H1 14 pt bold accent with 14 pt space before; H2 11 pt bold accent; H3 10 pt bold charcoal. Headings use keep-with-next. |
| Tables | Booktabs style: top rule, header rule, bottom rule (0.6 pt, accent); no vertical lines, no zebra. Header bold. Repeat header row on page breaks. Rows never split across pages. |
| Figures | Full text width (160 mm), centred, `KeepTogether(figure, caption)`. Caption: "Figure N. what is plotted; what to read; n and decoding mode." Effective resolution ≥ 150 dpi. |
| Length | Target 10–12 pages. No page except the last below 40 % filled; last page ≥ 25 % filled; no heading in the bottom 60 pt of a page. |

Markdown rendering: plain Markdown only (no HTML) so GitHub shows every link as a clickable link in its own blue. Image paths: `results/figures/…` in README, `../results/figures/…` in the report. One blank line and an italic caption under each image.

---

## 2. Figure fixes (Begad; `src/evaluation/plot_results.py` only — data unchanged)

Regenerate with `make_all_figures` from the existing CSVs. The `git diff` of `results/comparison/*.csv` must be empty; only PNGs and `plot_results.py` change.

| ID | File | Fix |
| :-- | :-- | :-- |
| F1 | `error_composition_test1` | Read Test-1 S/D/I from `seen_unseen_t1.csv` (group `all`), not from rows with `n_ref_words = 0`. Add a unit test that every plotted bar's S+D+I equals its WER within 0.01. |
| F2 | `nshot_curve_test1`, `…_unseen` | Draw ArTST as two unconnected markers (0-shot, Full) with no dashed line; move value labels off the markers/lines; move the footnote clear of the x-label; y-axis note that ArTST 0-shot is 119.82 (axis not clipped). |
| F3 | `fairness_t1` | Put `n, spk` labels inside the plot area below the title; rotate tick labels so they clear the footnote; keep hatched small groups and the `*` legend. |
| F4 | `latency_comparison` | Headroom on the y-axis so `0.509 s` does not touch the title; right panel unchanged. |
| F5 | `decoding_ablation_test1` | Offset value labels above the error-bar caps; use a third neutral colour (not the ArTST orange) for `beam_10`. |
| F6 | `dialect_gap` | Heatmap colour scale capped (e.g. `vmax = 150`) with an "off-scale" marker for ArTST 0-shot cells, so the other 24 cells remain readable. |

Gate **D1**: all nine PNGs ≥ 1,200 px wide (they are 1,267–2,373 px today), viewed at 100 % by the Reviewer with no overlapping text.

---

## 3. Generated tables (single source of truth for numbers)

`scripts/make_doc_tables.py` (Adham) reads only `results/` and rewrites the blocks between `<!-- BEGIN:<id> -->` and `<!-- END:<id> -->` in the three Markdown targets. `--check` exits non-zero if any block differs from what the data produces. `--facts` prints the §0 fact sheet so it can be diffed against this file.

| Block id | Content | Used in |
| :-- | :-- | :-- |
| `splits` | Train/val/Test 1–4: clips, hours, speakers | report §2, README |
| `headline` | Greedy WER, Tests 1–4 × {Whisper 0h, Whisper Full, ArTST 0-shot, ArTST Full}, with 95 % CI for Test 1 | README, report §5.2 |
| `nshot` | Whisper 0h…Full × Tests 1–4 (WER) + Test 1 CER | report §5.1 |
| `seen_unseen` | Test 1: seen / unseen / all × 4 headline models (+ n clips) | README, report §5.1 |
| `paired` | Paired-bootstrap Δ and CI, Tests 1–3 | report §5.2 |
| `decoding` | greedy / beam-5 / beam-10 for Test 1 and Test 2, all 9 models where available | report §5.4 |
| `errors_t1` | S/D/I counts and rates, Test 1, from `seen_unseen_t1.csv` | report §5.5 |
| `halluc` | % clips WER > 100 %, length ratio > 3, repeated 3-gram, per test | report §5.5 |
| `casablanca` | Per-country WER, 4 headline models | report §5.3 |
| `fairness` | Gender (3 groups) and age (8 groups): n clips, n speakers, WER, CI, small-group flag | report §5.6 |
| `latency` | Batch-1 latency, p95, RTF, greedy and beam-5 | report §5.7 |
| `training` | Per run: clips, epochs completed/planned, best step, best `val_mini` WER, wall-clock, GPU (no `val_full`/`probe` columns except `artst_full`, I2) | report §3 |
| `appendix_all` | All 9 models × 4 tests × available decodings, with CI and clip counts | report App. A |

Rules: S/D/I shown as "–" where `n_ref_words == 0` (I1); percentages to 2 dp; model labels fixed ("Whisper-small 0h", "Whisper-small Full", "ArTST 0-shot", "ArTST Full").

---

## 4. `README.md` (Abanoub; replaces the placeholder)

Length ≈ 150–180 lines; scannable in two minutes. No badges, no emoji, no banner image.

1. **Title and one-sentence description.** "Arabic ASR on Common Voice 18: N-shot fine-tuning of Whisper-small compared with ArTST." Under it one line: course, university, Phase 2, and the team table (below).
2. **Links row** (a plain table, real links): [GitHub repository](https://github.com/Eng-Abanoub-Soliman/Arabic_ASR_N-Shot-vs-ArTST) · [Google Drive root](https://drive.google.com/drive/folders/14P2nQYOCPEHj9o39mOj2wJ2-1YTlWlDN) · [Checkpoints](https://drive.google.com/drive/folders/1NHv9SS98zd40RFqsNnm3MF1Lyaf3QLg4) · [Predictions](https://drive.google.com/drive/folders/1QPXkZg_5seftJ6oPjMGSMu1D4Ab7R3zW) · [Deliverables](https://drive.google.com/drive/folders/19UzPOMqwNBaN_DNHEVwIqnGGlkf_hxMe) · [Technical report (PDF)](docs/Phase2_Technical_Report.pdf) · [Technical report (Markdown)](docs/TECHNICAL_REPORT.md).
3. **What we did** (one paragraph + 4 bullets): two papers, one protocol; data (CV-18, 23 train speakers vs 642 test speakers); models; test sets 1–4.
4. **Results at a glance.** Generated `headline` table (greedy WER, Tests 1–4) + Figure `nshot_curve_test1.png` + Figure `dialect_gap.png`. Directly under them, a short "Read this before quoting a number" list: ArTST 0-shot is the MGB-2 fine-tuned checkpoint; 0-shot Test-1 greedy output degenerates (119.82 %), beam-5 gives 80.79 %; training uses CE not CTC; 15.50 % of Test-1 prompts also appear in training (Whisper Full 10.89 % seen vs 21.40 % unseen; ArTST Full 10.43 % vs 15.94 %); one seed; link to report §6 for limitations.
5. **Team** (table): Track A / Paper 1 — Abanoub Soliman Naeim (8681), Yousef Ibrahim Saad (9135) — `openai/whisper-small`; Track B / Paper 2 — Begad Mohamed Hamdy (8584), Adham Zakaria Mohamed (8648) — `MBZUAI/artst_asr`. Papers cited with DOI/ACL links (Talafha et al., Interspeech 2023, <https://doi.org/10.21437/Interspeech.2023-1044>; Toyin et al., ArabicNLP 2023, <https://aclanthology.org/2023.arabicnlp-1.5>).
6. **Reproduce.** Three tiers, each with exact commands and expected output:
   - *Check the numbers (no GPU, 1 min):* `pip install -r requirements.txt`, `pytest -q`, `python scripts/make_doc_tables.py --check`.
   - *Re-score from stored predictions / re-run the benchmark (GPU):* `python -m src.evaluation.benchmark_runner --model whisper_small_full --tests all --modes greedy,beam_5`, `--check-matrix`, `--aggregate`; note predictions live in the Predictions Drive folder.
   - *Retrain (Colab Pro, A100 40 GB):* run notebooks `00` → `04` in order; the table of notebooks with purpose and approximate run time (Whisper 1h…Full 8.8–42.7 min each; ArTST Full 32.4 min — from `train_summary.json`); training CLI `python -m src.whisper_track.train_whisper …` / `python -m src.artst_track.train_artst …` with the flags confirmed by `--help` (D3 gate).
7. **Demo.** `python -m app.gradio_demo --whisper-ckpt <path> --artst-ckpt <path> [--share] [--mock]`; what the UI offers (microphone/upload, greedy/beam, Whisper N-shot variant selector, per-model latency); `notebooks/04_launch_gradio_demo.ipynb` for Colab.
8. **Repository layout** (trimmed tree, 15 lines, with the new `scripts/` folder) and **Data & compute** (HF repos, `/content/hf_cache`, checkpoints on Drive, `.gitignore` rules).
9. **Checkpoints.** Table of `final_best` folders in the Checkpoints Drive link (names from PHASE2_PLAN §2.1) and how to load them.

---

## 5. `docs/TECHNICAL_REPORT.md` (Yousef §2–4 & 5.1, 5.4, 5.7; Begad §3 ArTST & 5.3; Adham §5.5–5.6; Abanoub abstract, §6–8)

Engineering-report structure, numbered sections, ≈ 5,500–6,500 words, 9 figures + 11 tables.

| § | Title | Content | Figure / table |
| :-- | :-- | :-- | :-- |
| — | Title block, abstract (≤ 170 words) | Question, protocol, three headline results with CIs, the main caveat | — |
| 1 | Introduction | Why compare the two papers under one protocol; what is and is not reproduced (Whisper-small vs Paper 1's large-v2; fine-tuning an existing ArTST checkpoint, not pretraining) | — |
| 2 | Data and protocol | CV-18 splits, 16 kHz, 1–15 s filter, normalisation, speaker-disjointness, the 23-speaker limitation, `val_mini` (1,000 clips), Tests 2–4, 30 s cap, Test 3 = 2,466 clips | T1 `splits` |
| 3 | Models and training | Whisper-small (frozen conv stem, SpecAugment, dropout 0.1, LR 1e-5, effective batch 32, per-run epochs); ArTST (frozen feature encoder, LR 5e-5, 6 epochs); **D5**, **D6**; augmentation (`AudioAugmentor`), early stopping; LR-2e-5 insurance run and the pre-registered selection rule; hardware and wall-clock | T2 `training`; Fig 1 `training_curves` |
| 4 | Evaluation | WER/CER definition (corpus-level, spaces counted in CER), normaliser, bootstrap CIs (speaker-clustered for fairness), paired bootstrap, decoding modes, latency protocol | — |
| 5.1 | N-shot scaling (Track A) | Table T3 `nshot`; WER decreased 21.29 pp from 0h to Full; diminishing returns per doubling; **23-speaker confound**; seen vs unseen split | Fig 2 `nshot_curve_test1`; Fig 3 `nshot_curve_test1_unseen`; T4 `seen_unseen` |
| 5.2 | Whisper vs ArTST on in-domain MSA | Headline table, paired Δ with CIs, unseen-prompt gap (point differences only) | T5 `headline`, T6 `paired`; Fig 4 `model_comparison_bars` |
| 5.3 | Cross-domain: Tests 2–4 | Test 2 rise after CV fine-tuning (+3.43 pp); Test 3; Casablanca per country; no claim that any model "handles dialects" (all ≥ 60 % WER on Test 3, ≥ 75 % on Test 4 for fine-tuned models) | T7 `casablanca`; Fig 5 `dialect_gap` |
| 5.4 | Greedy vs beam search | Mixed effect for Whisper (beam-5 worse on 0h, 4h, 16h, Full; better on 1h, 2h, 8h), consistent small gain for ArTST Full (−0.52 / −0.58 pp), large effect on the degenerate ArTST 0-shot case | T8 `decoding`; Fig 6 `decoding_ablation_test1` |
| 5.5 | Error composition and degeneration | S/D/I (Test 1), hallucination table, ArTST 0-shot insertions (I3); cause *not investigated* | T9 `errors_t1`, T10 `halluc`; Fig 7 `error_composition_test1` |
| 5.6 | Fairness on Test 1 | Gender and age with n, speakers, CIs; small groups flagged; no causal claim; 70 % of train gender labels are `unknown` | T11 `fairness`; Fig 8 `fairness_t1` |
| 5.7 | Latency | Batch-1 numbers, RTF; ArTST 0-shot p95 3.39 s from runaway decoding; scope (one GPU, one dtype, 100 clips) | T12 `latency`; Fig 9 `latency_comparison` |
| 6 | Discussion | Findings in order of evidence strength; relation to Papers 1 and 2 (their published numbers listed with a "not comparable" note) | — |
| 7 | Limitations | Single seed (no seed-variance run, I6); no augmentation ablation (I6); 23 speakers; 15.50 % prompt overlap; ArTST initialisation and CE-vs-CTC; Whisper `val_full`/probe fields not reported (I2); Test 3 clip count (I4); batch-1 latency measured on one GPU; no LM fusion | — |
| 8 | Reproducibility and artifacts | Commit hash of the results (`git_commit` in the JSONs), seeds, versions (transformers 4.57.6, datasets 3.6.0, torch 2.14.1+cu130 from `train_summary.json`), all five links, how to rebuild tables and the PDF | — |
| — | References | IEEE style: Talafha 2023, Toyin 2023, Radford 2023 (Whisper), Ao 2022 (SpeechT5), Common Voice (Ardila 2020), FLEURS, MGB-3, Casablanca; HF model/dataset cards as links | — |
| A–C | Appendices | A: full results (`appendix_all`); B: per-country Casablanca for all 9 models; C: per-run training settings | — |

Each results subsection follows one pattern: *question → one sentence of setup → table/figure → three to five sentences of reading → caveat.* Figure numbers above are final; each PNG is used exactly once.

---

## 6. `docs/Phase2_Technical_Report.pdf` (Yousef)

**Source.** The PDF is built from `docs/TECHNICAL_REPORT.md` (one source of truth). `scripts/build_report_pdf.py` parses a restricted Markdown subset — ATX headings, paragraphs, pipe tables, images, bullet/numbered lists, fenced code, inline `**bold**`, `*italic*`, `` `code` ``, `[text](url)` — and **fails on anything else** (HTML, nested lists, footnotes).
**Engine.** ReportLab Platypus (pure Python; no GTK or system packages, works on Windows and Colab). WeasyPrint/pandoc are rejected: not installed here and need native libraries.
**Reproducibility.** `python scripts/build_report_pdf.py --src docs/TECHNICAL_REPORT.md --out docs/Phase2_Technical_Report.pdf`; ReportLab `invariant=1` plus fixed metadata date, so two builds give the same SHA-256. Fonts from matplotlib's data directory; no network. Dependencies in a new `requirements-docs.txt` (`reportlab`, `pymupdf`, `pypdf`, `requests`); `requirements.txt` is untouched.
**Links.** `[text](url)` become `<link href>` annotations (blue, underlined). Relative repository links are rewritten to `https://github.com/Eng-Abanoub-Soliman/Arabic_ASR_N-Shot-vs-ArTST/blob/main/<path>` and images are read from disk. The title page block carries the five links of §4 item 2 as a small two-column list. PDF bookmarks mirror H1/H2. Document properties: title, authors, subject.
**Environment note.** In the current sandbox `python.exe` is the Windows Store stub and fails ("file cannot be accessed"). Run the scripts in Colab, or on a local interpreter the user has approved for execution. Gate D0 checks `python --version` first.

---

## 7. Work packages and order

| Step | Owner | Output | Gate |
| :-- | :-- | :-- | :-- |
| 1. Environment + `requirements-docs.txt`, add `docs/_pdf_preview/` to `.gitignore` | Yousef | working interpreter | **D0** |
| 2. Figure fixes F1–F6 | Begad | 9 regenerated PNGs | **D1** |
| 3. `make_doc_tables.py` (+ `--check`, `--facts`) | Adham | generated blocks | **D2** |
| 4. Draft `TECHNICAL_REPORT.md` | all four (§5 split) | Markdown with generated blocks | **D4** |
| 5. Write `README.md` | Abanoub | front page | **D3** |
| 6. `build_report_pdf.py`, `verify_docs.py`, `verify_pdf.py` | Yousef / Adham | scripts + PDF | **D5** |
| 7. Link and render verification, fixes, rebuild | Reviewer + Yousef | verification log | **D6** |
| 8. Consistency pass and tag `docs-final` | Reviewer | tag | **D7** |

Timeline: Sat 19 Dec — steps 1–3 by 14:00, drafts by 22:00. Sun 20 Dec — step 6–7 by 12:00, step 8 by 13:00 (results freeze). Monday: no edits except typo fixes with a rebuilt, re-verified PDF.

---

## 8. Verification gates (binary; evidence = command output saved to `docs/_verification_log.txt` and committed)

**D0 — Environment.** `python --version` ≥ 3.10; `pip install -r requirements-docs.txt` succeeds; `git status` clean on `main`; all files in §0 present.

**D1 — Figures.** Nine PNGs regenerated; `git diff --stat results/comparison` shows no CSV change; each PNG opened at 100 %: no overlapping text, no label on a title, error-composition bars sum to their WER (Whisper 0h bar = 40.86), ArTST drawn as two unconnected points.

**D2 — Tables.** `python scripts/make_doc_tables.py --check` exits 0; `--facts` output matches the §0 fact sheet value by value; no cell prints `0` where `n_ref_words == 0`.

**D3 — README checklist.**
- [ ] Five external links present exactly as given in the brief, each a Markdown link with visible text; relative links resolve to existing files.
- [ ] Headline table and both figures render on GitHub (open the page after push; no broken image icons).
- [ ] Every disclosure in §0 "Mandatory disclosures" appears in the README.
- [ ] Every command in "Reproduce" was run (or `--help` checked) and the flags exist: confirmed so far in code: `benchmark_runner --model --tests --modes --check-matrix --aggregate --latency`, `gradio_demo --whisper-ckpt --artst-ckpt --share --mock`, `train_* --smoke --no-resume --cleanup`. The run-selection flag of `train_*` must be confirmed from `--help` before it is printed.
- [ ] ≤ 180 lines; no banned phrase; no badge, emoji or HTML.

**D4 — Report checklist.**
- [ ] All 12 sections present; abstract ≤ 170 words; 9 figures each used once with caption; 11+ tables generated.
- [ ] `verify_docs.py` passes: (a) banned-phrase scan; (b) every relative link and image path exists; (c) **number provenance** — every decimal number in README/report is in the set of values derivable from `results/` (rounded to 1–2 dp), pairwise differences of headline WERs, or an explicit allow-list (hyper-parameters, versions, dates); (d) the words "accuracy" and "accurate" appear only inside quoted titles; (e) every sentence containing "decreased"/"increased"/"fell"/"rose" carries a "pp" or "relative" qualifier.
- [ ] Human spot-check: Reviewer verifies 20 randomly chosen prose numbers against the CSV/JSON (log file/row).
- [ ] Claims that must NOT appear: augmentation helped; seed-stable results; ArTST is "better than Whisper" without the D5/D6/prompt-overlap/paired-CI context; any gender/age bias conclusion; cause of ArTST 0-shot degeneration stated as fact; Test-3 clip count 2,467.

**D5 — PDF build.** Build succeeds from a clean checkout; second build has the identical SHA-256; page count 10–14; all fonts embedded (`page.get_fonts()`); metadata set.

**D6 — PDF links and render (programmatic + visual).**
1. `scripts/verify_pdf.py --links`: extract every `/URI` annotation with PyMuPDF `page.get_links()` and cross-check with `pypdf` (`/Annots` → `/A` → `/URI`). The set must equal the expected set (five brief links + two paper links + HF/GitHub links used in the Markdown); no extra, no missing.
2. Reachability with `requests` (needs network access approved by the user; the sandbox has none): GitHub and Hugging Face/DOI/ACL URLs must return HTTP 200 (follow redirects). Drive folder URLs must return 200 and **not** redirect to `accounts.google.com` (a login redirect means the folder is not shared with "anyone with the link" → fail, fix sharing). Write status, final URL and timestamp per link to the log.
3. Link styling: link text is blue `#1D4ED8` and underlined (checked from span colour and drawn underline).
4. `verify_pdf.py --render`: each page rendered to `docs/_pdf_preview/page_NN.png` (130 dpi). The Reviewer opens **every** page image and ticks: margins even; no text touching figures; no clipped table; figures full width and legible; no heading stranded at the page bottom; no mostly-empty page; link colour visible; captions attached to their figures.
5. Automatic layout checks from the same run: all text blocks inside the margin box; no page < 40 % filled except the last (≥ 25 %); every image ≥ 150 dpi effective and ≥ 95 % of text width; no empty page.

**D7 — Consistency and release.** README, report and PDF show identical numbers (the PDF text re-extracted and compared with the generated tables); `make_doc_tables.py --check` still exits 0; paths and counts match `results/`; commit "docs: final README, technical report and PDF"; tag `docs-final`; push; open the GitHub README and report pages and the PDF download once to confirm they load.

**Fail rules.** Any D-gate failure is fixed in the Markdown or script and the PDF is rebuilt and re-verified from D5 onward. A number that cannot be traced to a file is deleted, not softened.

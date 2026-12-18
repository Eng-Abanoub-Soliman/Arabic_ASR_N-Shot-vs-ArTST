# Phase 2 — Repository, Colab Pro & Team Ownership Blueprint

This document defines the canonical folder structure, Git branching rules, shared interfaces, and Colab Pro + Google Drive checkpoints layout for **Speech Recognition System — Phase 2** (Alexandria University, Faculty of Engineering).

All Planner, Builder, and Reviewer agents MUST follow this layout so **Track A (Paper 1: N-Shot Whisper)** and **Track B (Paper 2: ArTST)** integrate cleanly with zero merge conflicts.

---

## 1. GitHub Monorepo Structure

```text
project-speach/
├── README.md                          # Project overview, setup, results tables, Google Drive checkpoint links, how to run demo
├── requirements.txt                   # Pinned dependencies (datasets>=2.19,<4.0, transformers, jiwer, gradio, etc.)
├── .gitignore                         # Ignores data/, checkpoints/, *.wav, *.parquet, *.safetensors, *.pt, *.bin
│
├── configs/                           # All experiment configs (no hardcoded hyperparameters in scripts)
│   ├── data_config.yaml               # Locked HF repo IDs, splits, 16kHz, 1–15s filter, N-shot hours, seed=42
│   ├── whisper_config.yaml            # Track A: openai/whisper-small, bf16, LR, batch size, decoding params
│   └── artst_config.yaml              # Track B: MBZUAI/artst_asr, bf16, LR, batch size, decoding params
│
├── src/
│   ├── __init__.py
│   │
│   ├── common/                        # [SHARED — Built first & merged to main]
│   │   ├── __init__.py
│   │   ├── text_normalizer.py         # Single source of truth for Arabic text normalization (diacritics, hamza, numerals, punctuation)
│   │   ├── audio_utils.py             # Audio loading, 16kHz mono resampling, duration filtering, SpecAugment/noise/speed augmentation
│   │   ├── dataset_builder.py         # Builds & locks deterministic manifests (Full train, 1h/2h/4h/8h/16h subsets, val, Test 1–4)
│   │   └── io_utils.py                # Config loader, seed setter, standardized JSON/CSV prediction & metric I/O
│   │
│   ├── whisper_track/                 # [TRACK A — Abanoub & Yousef: Paper 1 (N-Shot Whisper)]
│   │   ├── __init__.py
│   │   ├── model_whisper.py           # Loads WhisperProcessor & WhisperForConditionalGeneration (Arabic forced decoder IDs)
│   │   ├── train_whisper.py           # Independent N-shot training loop (1h, 2h, 4h, 8h, 16h, Full) + val monitoring + checkpointing
│   │   └── infer_whisper.py           # Batch & single-file inference with Greedy vs. Beam Search + confidence/latency
│   │
│   ├── artst_track/                   # [TRACK B — Begad & Adham: Paper 2 (ArTST)]
│   │   ├── __init__.py
│   │   ├── model_artst.py             # Loads SpeechT5Tokenizer, SpeechT5Processor, SpeechT5ForSpeechToText (MBZUAI/artst_asr)
│   │   ├── train_artst.py             # Fine-tuning on locked Full train set + val monitoring + checkpointing + LR scheduler
│   │   └── infer_artst.py             # Batch & single-file inference with Greedy vs. Beam Search (+ optional KenLM) + latency
│   │
│   └── evaluation/                    # [SHARED — Same scoring across both papers]
│       ├── __init__.py
│       ├── metrics.py                 # WER, CER, Substitutions, Deletions, Insertions (post shared text_normalizer)
│       ├── error_analysis.py          # Per-dialect breakdown (Test 1–4), Gender/Age fairness (Test 1), qualitative worst/best samples
│       ├── benchmark_runner.py        # Evaluates any checkpoint on Test 1–4 and saves standardized JSON/CSV to results/
│       └── plot_results.py            # Generates N-shot curve, Whisper vs. ArTST bar charts, dialect gap plots, latency plots
│
├── app/                               # [SHARED — Phase 2 Live Demo UI]
│   └── gradio_demo.py                 # Gradio app: mic recording + file upload + side-by-side Whisper vs. ArTST + Greedy/Beam toggle + latency
│
├── notebooks/                         # Thin Colab Pro launchers (import from src/ — no duplicate logic!)
│   ├── 00_setup_and_build_manifests.ipynb
│   ├── 01_track_a_whisper_nshot.ipynb
│   ├── 02_track_b_artst_finetune.ipynb
│   ├── 03_evaluate_and_plot_all.ipynb
│   └── 04_launch_gradio_demo.ipynb
│
├── tests/                             # Fast sanity/unit tests (run before merging any branch)
│   ├── test_normalizer.py             # Verifies Arabic normalization edge cases
│   ├── test_metrics.py                # Verifies WER/CER/SDI calculations
│   └── test_data_leakage.py           # Verifies 0 speaker/sample overlap across splits
│
├── results/                           # Small committed outputs for report & presentation (JSON, CSV, PNG only)
│   ├── manifests/                     # Locked lightweight split ID/metadata manifests (CSV/JSONL, no audio bytes)
│   ├── manifests_summary.json         # Exact logged hours, clip counts, dialect counts
│   ├── whisper/                       # Metrics & predictions summary per N-shot run
│   ├── artst/                         # Zero-shot vs. Fine-tuned metrics & predictions summary
│   ├── comparison/                    # Head-to-head tables (Whisper vs. ArTST across Test 1–4)
│   └── figures/                       # High-res PNG charts for slides
│
└── docs/                              # Project specifications, contracts, slides, documentation
    ├── DATA_CONTRACT.md               # Locked datasets, splits & Colab Pro compute contract
    ├── REPO_STRUCTURE.md              # This blueprint
    ├── PHASE2_PLAN.md                 # Planner's detailed execution roadmap & schedule
    ├── TECHNICAL_REPORT.md            # Phase 2 summary & documentation deliverable
    └── PRESENTATION_GUIDE.md          # 10-min script split across 4 students + Q&A prep
```

> **Note:** Keep `Arabic_ASR_Phase1_ALL_FOUR_FIXED.pdf` in `docs/` (or root) as reference for Phase 1.

---

## 2. Colab Pro Runtime & Google Drive Checkpoints Layout

Datasets are loaded **directly from Hugging Face inside Colab** (fast local `/content/` SSD — zero Drive space used for audio). **Only checkpoints & final deliverables** are stored persistently on **Google Drive**:

- **Active Colab Runtime (Ephemeral Fast SSD — `/content/`):**
  ```text
  /content/
  ├── repo/                            # Cloned GitHub repo (project-speach)
  └── hf_cache/                        # HF datasets & pretrained base models loaded directly in Colab
  ```
- **Persistent Google Drive (`/content/drive/MyDrive/Arabic_ASR_Phase2/`):**
  ```text
  MyDrive/Arabic_ASR_Phase2/
  ├── checkpoints/                     # Trained model weights (save_total_limit=2, resume_from_checkpoint=True)
  │   ├── whisper_1h/
  │   ├── whisper_2h/
  │   ├── whisper_4h/
  │   ├── whisper_8h/
  │   ├── whisper_16h/
  │   ├── whisper_full/
  │   └── artst_full/
  ├── predictions/                     # Full per-sample prediction JSONL files for error analysis
  └── deliverables/                    # Final presentation slides (.pptx/.pdf) & demo video (<= 5 min)
  ```
- **Persistent Lightweight Artifacts (GitHub Repo):**
  - Locked split manifests (sample IDs & durations only — tiny CSV/JSONL, zero audio bytes) in `results/manifests/`.
  - All evaluation metrics, error analysis summaries, and plots in `results/`.

---

## 3. Team Ownership & Git Branching Protocol (2 + 2 Split)

| Branch | Owner | Scope / Folders Touched |
| :--- | :--- | :--- |
| `main` | Supervisor / All (PR-only) | Stable, reviewed code only — no direct pushes |
| `shared/core` | Both pairs (Day 1 first!) | `configs/`, `src/common/`, `src/evaluation/`, `tests/`, `requirements.txt`, `.gitignore` |
| `track-a/whisper-nshot` | **Abanoub & Yousef** (Pair 1) | `src/whisper_track/`, `configs/whisper_config.yaml`, `notebooks/01_track_a_whisper_nshot.ipynb`, `results/whisper/` |
| `track-b/artst` | **Begad & Adham** (Pair 2) | `src/artst_track/`, `configs/artst_config.yaml`, `notebooks/02_track_b_artst_finetune.ipynb`, `results/artst/` |
| `feat/gradio-demo` | Shared (Day 2–3) | `app/gradio_demo.py`, `notebooks/04_launch_gradio_demo.ipynb` |
| `docs/final-deliverables` | All 4 students (Day 3) | `README.md`, `docs/TECHNICAL_REPORT.md`, `docs/PRESENTATION_GUIDE.md`, `results/figures/` |

**Golden Rule:** Colab notebooks in `notebooks/` MUST be **thin launchers** that `git clone` / `git pull` the repo and call functions/CLI scripts inside `src/`. Never bury core model or metric logic inside notebook cells!

---

## 4. Standardized Cross-Track Interface Contract

To ensure `src/evaluation/` and `app/gradio_demo.py` work identically for both **Whisper** and **ArTST**, both inference modules MUST expose the same prediction record format (JSONL):

```json
{
  "sample_id": "cv18_test_00042",
  "dataset": "cv18_test",
  "dialect": "MSA",
  "gender": "male",
  "age": "twenties",
  "duration_sec": 4.82,
  "reference_raw": "الذكاء الاصطناعي يغير العالم.",
  "prediction_raw": "الذكاء الاصطناعي يغير العالم",
  "reference_norm": "الذكاء الاصطناعي يغير العالم",
  "prediction_norm": "الذكاء الاصطناعي يغير العالم",
  "decoding_mode": "beam_5",
  "inference_time_sec": 0.18,
  "model_name": "whisper_small_full"
}
```

And both `infer_whisper.py` and `infer_artst.py` MUST expose a uniform Python callable for `app/gradio_demo.py`:
```python
def transcribe_audio(
    audio_path_or_array,
    sampling_rate: int = 16000,
    decoding_mode: str = "greedy",  # "greedy" | "beam"
    num_beams: int = 5,
) -> dict:
    """Returns: {"text": str, "normalized_text": str, "latency_sec": float, "model": str, "alternatives": list[str]}"""
```

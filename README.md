# Arabic Speech Recognition System — Phase 2 (N-Shot Whisper vs. ArTST)

**Course:** Speech Recognition System — Alexandria University, Faculty of Engineering  
**Team Split (4 Students — 2 + 2):**
- **Track A (Paper 1 — N-Shot Benchmarking of Whisper):** Abanoub Soliman Naeim & Yousef Ibrahim Saad
- **Track B (Paper 2 — ArTST: Arabic Text and Speech Transformer):** Begad Mohamed Hamdy & Adham Zakaria Mohamed

---

## Project Overview

This repository implements and evaluates **both** Phase 1 research papers under a **single controlled experimental protocol** (identical 16 kHz audio preprocessing, identical Arabic text normalization, locked train/validation splits, and identical held-out in-domain + cross-dialect test sets):

1. **Track A — Paper 1 ([Talafha et al., Interspeech 2023]):** N-Shot Benchmarking of `openai/whisper-small` (`Zero-shot`, `1h`, `2h`, `4h`, `8h`, `16h`, `Full`) + cross-dialect robustness tests.
2. **Track B — Paper 2 ([Toyin et al., ArabicNLP 2023]):** Fine-tuning & evaluating `MBZUAI/artst_asr` (`SpeechT5ForSpeechToText`, ~155M params) on the exact same locked dataset + Greedy vs. Beam Search decoding & latency benchmarking.

---

## Repository Layout

```text
project-speach/
├── configs/                # YAML configs (data, whisper, artst)
├── src/
│   ├── common/             # Shared data pipeline, 16kHz audio utils, augmentation, Arabic normalizer
│   ├── whisper_track/      # Track A (Abanoub & Yousef)
│   ├── artst_track/        # Track B (Begad & Adham)
│   └── evaluation/         # Shared WER/CER, error analysis, per-dialect & fairness metrics, plots
├── app/                    # Gradio Live Demo UI (side-by-side Whisper vs. ArTST)
├── notebooks/              # Thin Google Colab Pro launchers
├── tests/                  # Unit tests (normalizer, metrics, data-leakage checks)
├── results/                # Locked lightweight manifests + evaluation summaries + figures
└── docs/                   # DATA_CONTRACT.md, REPO_STRUCTURE.md, Phase 1 report, presentation docs
```

See [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) and [docs/REPO_STRUCTURE.md](docs/REPO_STRUCTURE.md) for full specifications.

---

## Storage & Compute Workflow (Google Colab Pro + Google Drive)

- **Datasets:** Loaded directly from Hugging Face inside Colab (`/content/hf_cache/`) — **never committed to GitHub or stored on Google Drive**.
- **Checkpoints:** Saved persistently to Google Drive (`/content/drive/MyDrive/Arabic_ASR_Phase2/checkpoints/`) with `save_total_limit=2` and `resume_from_checkpoint=True`.
- **Code, Locked Manifests & Results:** Tracked in this GitHub repository.

---

## Quick Start (Team Git Workflow)

```bash
# 1. Clone repo
git clone <YOUR_GITHUB_REPO_URL>
cd project-speach

# 2. Switch to your track branch
# Track A (Abanoub & Yousef):
git checkout -b track-a/whisper-nshot

# Track B (Begad & Adham):
git checkout -b track-b/artst
```

### Step 1: Build & Lock Shared Manifests (Run Once in Colab Pro)
Open `notebooks/00_setup_and_build_manifests.ipynb` in Google Colab Pro (L4/A100, High-RAM) to:
1. Verify all 4 Hugging Face datasets & lock deterministic split manifests in `results/manifests/`.
2. Verify `0` speaker (`client_id`) overlap across `train`, `validation`, and `test`.
3. Run unit tests (`pytest tests/`).
4. Commit & push `results/manifests/` and `results/manifests_summary.json` to `main` so both tracks share the exact same splits.

# Arabic ASR on Common Voice 18: N-Shot Whisper-small vs ArTST

Speech Recognition System, Phase 2 — Faculty of Engineering, Alexandria University.

| Resource | Link |
| :--- | :--- |
| Code | [GitHub repository](https://github.com/Eng-Abanoub-Soliman/Arabic_ASR_N-Shot-vs-ArTST) |
| Artifacts | [Google Drive root](https://drive.google.com/drive/folders/14P2nQYOCPEHj9o39mOj2wJ2-1YTlWlDN) · [Checkpoints](https://drive.google.com/drive/folders/1NHv9SS98zd40RFqsNnm3MF1Lyaf3QLg4) · [Predictions](https://drive.google.com/drive/folders/1QPXkZg_5seftJ6oPjMGSMu1D4Ab7R3zW) · [Deliverables](https://drive.google.com/drive/folders/19UzPOMqwNBaN_DNHEVwIqnGGlkf_hxMe) |
| Report | [Technical report (PDF)](docs/Phase2_Technical_Report.pdf) · [Technical report (Markdown)](docs/TECHNICAL_REPORT.md) |

## What We Did

We implemented and evaluated two Arabic automatic speech recognition recipes under one controlled protocol: shared 16 kHz mono audio loading, shared Arabic text normalisation, locked speaker-disjoint Common Voice 18 splits, and identical scoring across four test sets.

- **Data:** Common Voice 18 Arabic filtered to 1–15 s (`28,407` training clips, `32.40 h`, `23` unique speakers; `2,442` validation clips, `62` speakers; `2,484` Test 1 clips, `642` speakers; zero speaker overlap).
- **Track A (N-shot Whisper):** Fine-tuned `openai/whisper-small` independently on nested `1h`, `2h`, `4h`, `8h`, `16h`, and `Full` (`32.40 h`) budgets with frozen convolutional front-end, SpecAugment, and dropout `0.1`.
- **Track B (ArTST):** Fine-tuned `MBZUAI/artst_asr` (`SpeechT5ForSpeechToText`) on the same `Full` training split with frozen CNN feature encoder and selected LR `5e-5` over an LR `2e-5` candidate on `val_mini` WER.
- **Cross-domain tests:** Evaluated all nine checkpoints zero-shot on Test 2 FLEURS `ar_eg` (`428` clips), Test 3 MGB-3 Egyptian (`2,466` clips), and Test 4 Casablanca across 8 countries (`3,468` clips), all capped at 30 s.

## Results at a Glance

<!-- BEGIN:headline -->
| Model | Test 1 WER (%) | Test 1 95% CI (%) | Test 2 WER (%) | Test 3 WER (%) | Test 4 WER (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Whisper-small 0h | 40.86 | [37.93, 45.05] | 28.01 | 75.87 | 106.82 |
| Whisper-small Full | 19.57 | [18.61, 20.53] | 31.44 | 73.08 | 86.23 |
| ArTST 0-shot | 119.82 | [108.40, 131.89] | 17.76 | 80.70 | 293.28 |
| ArTST Full | 14.98 | [14.10, 15.87] | 17.56 | 60.98 | 94.23 |

Source: `results/comparison/all_metrics.csv` (greedy decoding).
<!-- END:headline -->

![Whisper-small N-shot scaling curve and ArTST reference markers on Test 1](results/figures/nshot_curve_test1.png)

*Figure 1. Whisper-small greedy WER across 0h to 32.4h on Test 1 (2,484 clips) with unconnected ArTST 0-shot and Full markers; all training budgets share 23 unique speakers.*

![Cross-domain dialect gap across Tests 1 to 4 and Casablanca country heatmap](results/figures/dialect_gap.png)

*Figure 2. Cross-domain greedy WER from Test 1 (CV-18 MSA) to Test 4 (Casablanca) and per-country Casablanca WER with the colour scale capped at 150%.*

Read this before quoting a number:

- **ArTST 0-shot is not untrained:** `MBZUAI/artst_asr` is already fine-tuned on MGB-2; here "0-shot" means zero Common Voice 18 training (D6).
- **ArTST 0-shot greedy degeneration:** On Test 1 greedy decoding reached `119.82%` WER (`11,841` insertions, `23.59%` of clips above `100%` WER), while beam-5 gave `80.79%` and FLEURS greedy gave `17.76%`; the root cause was not investigated.
- **Objective deviation:** Hugging Face `SpeechT5ForSpeechToText` trains with cross-entropy seq2seq loss rather than the CTC recipe in Paper 2 (D5).
- **Prompt overlap and speakers:** `15.50%` (`385/2,484`) of Test 1 prompts appear in training (Whisper-small Full `10.89%` seen vs `21.40%` unseen; ArTST Full `10.43%` seen vs `15.94%` unseen), and all training splits contain only `23` speakers vs `642` in Test 1.
- **Scope and comparability:** We used `openai/whisper-small` (not `large-v2` as in Paper 1), one training seed (`42`), and did not run augmentation or seed-variance ablations; published numbers from Papers 1 and 2 are not comparable with ours. See [Section 7 of the technical report](docs/TECHNICAL_REPORT.md) for all limitations.

## Team and Source Papers

| Track | Members (ID) | Base Model | Reference Paper |
| :--- | :--- | :--- | :--- |
| Track A (Paper 1) | Abanoub Soliman Naeim (8681), Yousef Ibrahim Saad (9135) | `openai/whisper-small` | [Talafha et al., Interspeech 2023](https://doi.org/10.21437/Interspeech.2023-1044) |
| Track B (Paper 2) | Begad Mohamed Hamdy (8584), Adham Zakaria Mohamed (8648) | `MBZUAI/artst_asr` | [Toyin et al., ArabicNLP 2023](https://aclanthology.org/2023.arabicnlp-1.5) |

## Reproduce

### 1. Check the Numbers (No GPU, 1 min)

```bash
pip install -r requirements.txt
pytest -q -m "not slow"
python scripts/make_doc_tables.py --check
```

Expected output: `72 passed` (plus `2` figure tests) and `OK` for both Markdown targets with exit code `0`.

### 2. Re-Run Benchmarks or Aggregation (GPU)

Stored per-sample JSONL files live in the [Predictions](https://drive.google.com/drive/folders/1QPXkZg_5seftJ6oPjMGSMu1D4Ab7R3zW) Drive folder.

```bash
python -m src.evaluation.benchmark_runner --model whisper_small_full --tests all --modes greedy,beam_5
python -m src.evaluation.benchmark_runner --model artst_full --tests test_1_cv18 --modes greedy,beam_5,beam_10
python -m src.evaluation.benchmark_runner --model whisper_small_full --tests test_1_cv18 --modes greedy,beam_5 --latency
python -m src.evaluation.benchmark_runner --check-matrix --aggregate
```

### 3. Retrain (Colab Pro, A100 40 GB)

Run notebooks `00` through `04` in order, or invoke the training CLIs directly:

```bash
python -m src.whisper_track.train_whisper --runs whisper_1h,whisper_2h,whisper_4h,whisper_8h,whisper_16h,whisper_full
python -m src.artst_track.train_artst --runs artst_full,artst_full_lr2e5
```

Both CLIs accept `--smoke`, `--no-resume`, `--max-steps`, `--hardware`, and `--cleanup` (opt-in).

| Notebook | Purpose | Measured Runtime (A100 40 GB) |
| :--- | :--- | ---: |
| [00_setup_and_build_manifests.ipynb](notebooks/00_setup_and_build_manifests.ipynb) | Verify HF datasets and lock speaker-disjoint CV-18 manifests | ~10 min |
| [01_track_a_whisper_nshot.ipynb](notebooks/01_track_a_whisper_nshot.ipynb) | Train Whisper-small 1h–Full and benchmark | 8.8–42.7 min/run |
| [02_track_b_artst_finetune.ipynb](notebooks/02_track_b_artst_finetune.ipynb) | Train ArTST Full, select LR winner, and benchmark | 32.4 min (`artst_full`) |
| [03_evaluate_and_plot_all.ipynb](notebooks/03_evaluate_and_plot_all.ipynb) | Full matrix, error analysis, fairness, paired tests, figures | ~40 min |
| [04_launch_gradio_demo.ipynb](notebooks/04_launch_gradio_demo.ipynb) | Mount Drive and launch HTTPS Gradio demo (`--share`) | Interactive |

## Live Demo

```bash
python -m app.gradio_demo --whisper-ckpt <path_or_hf_id> --artst-ckpt <path_or_hf_id> [--share] [--mock]
```

The Gradio interface provides microphone recording and file upload, greedy vs beam width (`2–10`), a Whisper N-shot variant selector, Whisper repetition guard enabled by default, raw and normalised Arabic transcripts, and per-model latency and RTF. Use [04_launch_gradio_demo.ipynb](notebooks/04_launch_gradio_demo.ipynb) on Colab for HTTPS microphone access.

## Repository Layout and Data Policy

```text
Arabic_ASR_N-Shot-vs-ArTST/
├── configs/        # Locked data_config.yaml, whisper_config.yaml, artst_config.yaml
├── src/
│   ├── common/     # Shared audio resampling, normaliser, manifest builder, inference utils
│   ├── whisper_track/  # Track A model, training CLI, inference wrapper
│   ├── artst_track/    # Track B model, training CLI, inference wrapper
│   └── evaluation/     # Corpus WER/CER, error analysis, fairness, benchmark runner, plots
├── app/            # Gradio side-by-side live demo UI
├── notebooks/      # Thin Colab Pro launchers (00 to 04)
├── scripts/        # Table generator, PDF builder, doc and PDF verifiers
├── tests/          # Unit and safety tests (normaliser, metrics, collators, demo)
├── results/        # Locked manifests, JSON/CSV summaries, and 200 dpi figures
└── docs/           # Contracts, technical report (MD + PDF), verification log
```

Datasets stream directly from Hugging Face into Colab local SSD (`/content/hf_cache`) and are never committed to Git or stored on Drive. Large audio files, checkpoints, and prediction JSONLs are excluded by `.gitignore`.

## Checkpoints

All trained weights live in the [Checkpoints](https://drive.google.com/drive/folders/1NHv9SS98zd40RFqsNnm3MF1Lyaf3QLg4) Drive folder as self-contained `final_best/` directories (`model`, `processor`/`tokenizer`, `generation_config`, `trainer_state.json`): `whisper_1h/final_best`, `whisper_2h/final_best`, `whisper_4h/final_best`, `whisper_8h/final_best`, `whisper_16h/final_best`, `whisper_full/final_best`, and `artst_full/final_best` (plus non-selected `artst_full_lr2e5/final_best`). Load any checkpoint through `src.whisper_track.infer_whisper.load_transcriber` or `src.artst_track.infer_artst.load_transcriber`.

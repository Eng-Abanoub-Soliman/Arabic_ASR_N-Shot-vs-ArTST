# Arabic Automatic Speech Recognition on Common Voice 18: Controlled Comparison of N-Shot Whisper-small and ArTST

**Course:** Speech Recognition System — Phase 2 Technical Report  
**Institution:** Faculty of Engineering, Alexandria University  
**Date:** December 2026

**Team Members:**
- Abanoub Soliman Naeim — ID: 8681
- Yousef Ibrahim Saad — ID: 9135
- Begad Mohamed Hamdy — ID: 8584
- Adham Zakaria Mohamed — ID: 8648

## Abstract

We compared two published Arabic speech recognition paradigms under one controlled protocol: N-shot fine-tuning of `openai/whisper-small` across 1h to 32.40 h of Common Voice 18 (Track A) and full-budget fine-tuning of the Arabic-pretrained SpeechT5 model `MBZUAI/artst_asr` (Track B). Both tracks shared identical 16 kHz audio loading, Arabic text normalisation, speaker-disjoint splits (28,407 training clips from 23 speakers; 2,484 Test 1 clips from 642 speakers), and corpus-level WER scoring across four benchmarks. On Test 1 greedy decoding, Whisper-small WER decreased by 21.29 pp from 40.86% (95% CI 37.93–45.05) at 0h to 19.57% (18.61–20.53) at Full, while ArTST Full reached 14.98% (14.10–15.87), 4.59 pp lower than Whisper-small Full (paired 95% CI 3.80–5.34). On unseen prompts (84.50% of Test 1), WER was 21.40% for Whisper-small Full and 15.94% for ArTST Full. Because `MBZUAI/artst_asr` starts from an MGB-2 fine-tuned checkpoint and trains with cross-entropy rather than CTC, these results reflect controlled system adaptation rather than pretraining parity.

## 1. Introduction

Published Word Error Rates (WER) from separate Arabic ASR studies are rarely comparable because papers differ in training splits, duration filters, Arabic text normalisation, decoding budgets, and dialect mixtures. In Phase 1, our team reviewed two complementary Arabic ASR recipes: Talafha et al. (Interspeech 2023), who benchmarked N-shot adaptation of Whisper, and Toyin et al. (ArabicNLP 2023), who introduced ArTST, a SpeechT5 architecture pretrained on Arabic speech and text.

In Phase 2, we implemented both tracks in one repository and evaluated every checkpoint through a single audio loader, normaliser, manifest set, 30.0 s cap, and corpus WER/CER scorer. This work is a controlled comparative reproduction, not a literal replication of either paper. Three scope differences apply throughout:

- **Model scale (Track A):** We fine-tuned `openai/whisper-small` (244M parameters) rather than `whisper-large-v2` (1.55B) used in parts of Talafha et al., fitting all seven N-shot runs (0h through Full) within Colab Pro limits.
- **Checkpoint initialisation (Track B, disclosure D6):** We fine-tuned the public `MBZUAI/artst_asr` checkpoint (155M parameters), which is already fine-tuned on MGB-2 broadcast Arabic, rather than pretraining from scratch. "0-shot" therefore denotes zero Common Voice 18 training, not zero prior Arabic ASR supervision.
- **Training objective (Track B, disclosure D5):** Hugging Face `SpeechT5ForSpeechToText` trains with sequence-to-sequence cross-entropy without a CTC head, whereas Toyin et al.'s fairseq recipe trained with CTC.

Published WERs from Talafha et al. and Toyin et al. are therefore not directly comparable with our numbers.

## 2. Data and Protocol

Training, validation, and Test 1 used `MohamedRashad/common-voice-18-arabic`, decoded to 16 kHz mono float32, filtered to [1.0, 15.0] s, and kept when normalised text had at least 2 characters. `src/common/dataset_builder.py` verified zero speaker overlap across train, val, and test `client_id` sets and locked CSV manifests in `results/manifests/`. N-shot subsets (1h, 2h, 4h, 8h, 16h) were nested duration prefixes of the seed-42 shuffled Full split. For in-loop checkpoint selection, `cv18_val_mini` sampled 1,000 validation clips (seed 42, sorted by `hf_index`), cutting in-loop generation time without touching held-out test sets.

<!-- BEGIN:splits -->
| Split | Dataset | Clips | Hours | Speakers | Role |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Train Full (`cv18_train_full`) | Common Voice 18 MSA | 28,407 | 32.396 | 23 | Full fine-tuning (Track A & B) |
| Train N-shot (`1h` / `2h` / `4h` / `8h` / `16h`) | Common Voice 18 MSA | 839 / 1,704 / 3,456 / 6,959 / 13,980 | 1.00–16.00 | 23 | Nested N-shot prefixes (Track A) |
| Validation Full (`cv18_val`) | Common Voice 18 MSA | 2,442 | 3.000 | 62 | End-of-run validation |
| Validation Mini (`cv18_val_mini`) | Common Voice 18 MSA | 1,000 | 1.206 | 62 | In-loop early stopping (seed 42) |
| Test 1 (`test_1_cv18`) | Common Voice 18 MSA | 2,484 | 2.999 | 642 | In-domain MSA & fairness |
| Test 2 (`test_2_fleurs`) | FLEURS `ar_eg` | 428 | 1.30 | – | Accented MSA (zero-shot) |
| Test 3 (`test_3_mgb3`) | MGB-3 Arabic | 2,466 | 5.18 | – | Egyptian dialect (zero-shot) |
| Test 4 (`test_4_casablanca`) | Casablanca (8 countries) | 3,468 | 3.99 | – | Pan-Arab dialects (zero-shot) |

Source: `results/manifests_summary.json`, `results/manifests/cv18_val_mini.csv`, `results/comparison/all_metrics.csv`.
<!-- END:splits -->

Two Common Voice 18 properties constrain interpretation. First, **speaker diversity**: the 32.396 h training split contains only 23 unique speakers versus 642 in Test 1, and all N-shot budgets share those same 23 speakers. Second, **prompt overlap** (`sentence_overlap.json`): 385 of 2,484 Test 1 clips (15.50%) and 563 of 2,442 validation clips (23.05%) share an exact normalised prompt with `cv18_train_full`. Section 5 therefore reports both all-clip and unseen-prompt (2,099 clips) Test 1 WER.

Zero-shot cross-domain testing used three untouched corpora: **Test 2** (`google/fleurs`, `ar_eg`, 428 clips, 1.30 h accented MSA); **Test 3** (`MohamedRashad/MGB-3-Arabic`, 2,466 clips, 5.18 h Egyptian broadcast speech — one of the 2,467 raw clips in `DATA_CONTRACT.md` was dropped by `dataset_builder.py` for having < 2 normalised characters or <= 0.1 s duration, finding I4); and **Test 4** (`UBC-NLP/Casablanca`, 3,468 clips, 3.99 h across 8 countries, capped at 0.5 h/country). All evaluation audio was capped identically at 30.0 s for both tracks (zero clips truncated). Both tracks trained and scored on `reference_norm` from `get_normalizer()` (`configs/data_config.yaml`): NFKC, diacritic/tatweel removal, Alef/Alef-Maksura normalisation, Eastern/Persian digit conversion, punctuation/Latin stripping (retaining `%` and `@`), and whitespace collapse while keeping Teh Marbuta distinct from Heh.

## 3. Models and Training

Both tracks used effective batch size 32 (16 x 2), `bf16`, fused AdamW, weight decay 0.01, gradient clipping 1.0, 10% linear warmup with linear decay, seed 42, and train-only waveform augmentation (`WorkerSeededAugmentor`: `apply_prob = 0.5`, speed `{0.9, 1.0, 1.1}` at `p = 0.3`, Gaussian noise 15–30 dB at `p = 0.3`, gain [-6, 6] dB at `p = 0.3`). Label smoothing was disabled in both tracks so Hugging Face `Trainer` retained `labels` to construct `decoder_input_ids`.

- **Track A (Whisper-small):** Six independent runs (`1h` to `Full`) restarted from base `openai/whisper-small` with seed 42, frozen `encoder.conv1`, `encoder.conv2`, and `encoder.embed_positions`, `dropout = 0.1`, internal SpecAugment (`mask_time_prob = 0.05`, `mask_feature_prob = 0.05`), LR `1e-5`, and non-reentrant gradient checkpointing (`use_reentrant = False`). Generation set `language = "arabic"`, `task = "transcribe"`, and `forced_decoder_ids = None`; `whisper_small_0h` kept stock `suppress_tokens`, whereas fine-tuned runs cleared `suppress_tokens` and preserved `begin_suppress_tokens`.
- **Track B (ArTST):** `SpeechT5ForSpeechToText` from `MBZUAI/artst_asr` froze its convolutional feature encoder (`freeze_feature_encoder = true`), used `group_by_length = true` on `input_length`, enforced `padding = True, return_attention_mask = True` (`torch.long`), and set validation `generation_max_length = 200` and test `max_length = 450`. We trained `artst_full` for 6 epochs (5,328 steps) at LR `5e-5` and ran a pre-registered insurance candidate `artst_full_lr2e5` at `2e-5`; `artst_full` won on `best_val_mini_wer` (10.52% at step 5,100 vs 12.04% at step 4,500, `selection.json`).

<!-- BEGIN:training -->
| Run | Clips | Epochs | Best Step | Best val_mini WER (%) | Early Stop | Wall-Clock (min) | GPU |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- |
| Whisper-small 1h | 839 | 12/12 | 300 | 28.79 | No | 8.8 | A100 40 GB |
| Whisper-small 2h | 1,704 | 10/10 | 500 | 26.18 | No | 9.1 | A100 40 GB |
| Whisper-small 4h | 3,456 | 8/8 | 600 | 23.85 | No | 11.4 | A100 40 GB |
| Whisper-small 8h | 6,959 | 5.51/6 | 600 | 21.92 | Yes | 14.6 | A100 40 GB |
| Whisper-small 16h | 13,980 | 5/5 | 2,100 | 18.01 | No | 22.6 | A100 40 GB |
| Whisper-small Full | 28,407 | 5/5 | 4,000 | 14.84 | No | 42.7 | A100 40 GB |
| ArTST Full (LR 5e-5, selected) | 28,407 | 6/6 | 5,100 | 10.52 | No | 32.4 | A100 40 GB |
| ArTST Full (LR 2e-5, not selected) | 28,407 | 6/6 | 4,500 | 12.04 | No | 11.1 | A100 80 GB |

Source: `results/{whisper,artst}/*/train_summary.json` and `results/artst/selection.json`. Only `artst_full` logged distinct `val_full_wer` (10.76%) and `train_probe_wer` (10.69%); those fields are omitted for other runs (see Section 7).
<!-- END:training -->

Hardware note (finding I5): `artst_full_lr2e5` ran on an A100 80 GB (11.1 min, 269.0 samples/s), whereas every other run used an A100 40 GB (8.8–42.7 min for Whisper; 32.4 min for `artst_full`); we therefore never compare wall-clock times across the two ArTST LR runs. Early stopping (patience 3, threshold 0.1 pp) triggered only on `whisper_8h` (best step 600).

![Validation WER training curves across all Whisper N-shot and ArTST runs](../results/figures/training_curves.png)

*Figure 1. Validation WER on `val_mini` (1,000 clips, greedy) vs training step across all six Whisper-small N-shot runs and both ArTST Full candidates; stars mark each run's selected checkpoint.*

## 4. Evaluation Methodology

All nine checkpoints (`whisper_small_0h` through `whisper_small_full`, `artst_zeroshot`, `artst_full`) were evaluated through `src/evaluation/benchmark_runner.py` via the shared `Transcriber` protocol.

- **Corpus WER/CER & normaliser check:** WER is `(S + D + I) / N_ref_words * 100` summed over the corpus (values > 100% occur when insertions exceed reference length); CER uses the same corpus formula including spaces (`jiwer` default). `score_records` asserts on every clip that `get_normalizer()` reproduces both `prediction_norm` and `reference_norm`.
- **Bootstrap & paired tests:** `bootstrap_ci` runs 1,000 resamples (seed 42) for 95% percentile CIs, clustered by speaker (`client_id`) for Test 1 fairness. `paired_bootstrap` compares Whisper-small Full minus ArTST Full on shared utterance indices (`Delta > 0` means Whisper has higher WER).
- **Decoding & latency:** Canonical modes via `parse_decoding_mode` are `greedy`, `beam_5`, and `beam_10` (`artst_full` Test 1 only), all with repetition guards OFF. Batch-1 latency was profiled separately (`run_latency_benchmark`, A100 40 GB, `bf16`, 5 warmup + 100 Test 1 clips, `mean_audio_sec = 4.13 s`, CUDA-synchronised); batched CSV times are never quoted (finding I7).

## 5. Results

### 5.1 N-Shot Scaling (Track A)

How rapidly does `openai/whisper-small` adapt from 0h to 32.40 h of CV-18, and how much transfers to unseen prompts? We scored all seven Whisper checkpoints across Tests 1–4 (greedy) and split Test 1 by prompt overlap.

<!-- BEGIN:nshot -->
| Model | Train Hours | Test 1 WER (%) | Test 1 CER (%) | Test 2 WER (%) | Test 3 WER (%) | Test 4 WER (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper-small 0h | 0 | 40.86 | 18.17 | 28.01 | 75.87 | 106.82 |
| Whisper-small 1h | 1 | 31.86 | 9.86 | 34.01 | 67.47 | 82.79 |
| Whisper-small 2h | 2 | 29.85 | 9.12 | 33.77 | 70.95 | 83.86 |
| Whisper-small 4h | 4 | 27.33 | 8.40 | 34.33 | 72.52 | 85.28 |
| Whisper-small 8h | 8 | 25.99 | 7.86 | 33.65 | 68.93 | 82.08 |
| Whisper-small 16h | 16 | 22.32 | 6.83 | 32.95 | 71.20 | 86.23 |
| Whisper-small Full | 32.40 | 19.57 | 6.00 | 31.44 | 73.08 | 86.23 |

Source: `results/comparison/all_metrics.csv` (greedy decoding).
<!-- END:nshot -->

![Whisper-small N-shot scaling curve and ArTST markers on Test 1 all prompts](../results/figures/nshot_curve_test1.png)

*Figure 2. Whisper-small greedy WER across 0h–32.4h on Test 1 (n = 2,484, 95% CIs) with unconnected ArTST 0-shot (119.82%) and ArTST Full (14.98%) markers.*

![Whisper-small N-shot scaling curve and ArTST markers on Test 1 unseen prompts](../results/figures/nshot_curve_test1_unseen.png)

*Figure 3. Whisper-small greedy WER on Test 1 unseen prompts only (n = 2,099, 95% CIs) with unconnected ArTST 0-shot (122.44%) and ArTST Full (15.94%) markers.*

<!-- BEGIN:seen_unseen -->
| Model | Seen (n=385) WER [95% CI] | Unseen (n=2,099) WER [95% CI] | All (n=2,484) WER [95% CI] | Unseen - Seen (pp) |
| :--- | ---: | ---: | ---: | ---: |
| Whisper-small 0h | 33.62 [30.20, 37.24] | 42.39 [38.63, 47.35] | 40.86 [37.49, 45.26] | 8.76 |
| Whisper-small Full | 10.89 [8.85, 13.07] | 21.40 [19.92, 23.06] | 19.57 [18.18, 21.07] | 10.51 |
| ArTST 0-shot | 107.37 [81.28, 140.61] | 122.44 [106.54, 138.83] | 119.82 [105.07, 134.82] | 15.07 |
| ArTST Full | 10.43 [8.37, 12.84] | 15.94 [14.61, 17.29] | 14.98 [13.76, 16.30] | 5.51 |

Source: `results/comparison/seen_unseen_t1.csv` (Test 1, greedy; prompt overlap = 15.50%).
<!-- END:seen_unseen -->

Test 1 greedy WER decreased by 21.29 pp from 40.86% (37.93–45.05) at 0h to 19.57% (18.61–20.53) at Full, with 9.00 pp gained in the first hour (31.86%) and smaller reductions per doubling thereafter (2.01, 2.52, 1.34, 3.67, and 2.75 pp). CER fell by 12.17 pp (18.17% to 6.00%). Prompt overlap inflated overall scores: by Full, Whisper's unseen-minus-seen gap reached 10.51 pp (10.89% seen vs 21.40% unseen), yet unseen-prompt WER still decreased by 20.99 pp from 0h (42.39% to 21.40%), confirming genuine acoustic adaptation. Caveat: all subsets share the same 23 training speakers and a single seed (42), so sub-1.5 pp step differences (e.g., 4h vs 8h) are within run noise.

### 5.2 Whisper vs ArTST on In-Domain MSA

How do Whisper-small and ArTST compare at 0h and Full on Test 1? Tables 5–6 and Figure 4 report greedy WER across Tests 1–4 and paired-bootstrap differences.

<!-- BEGIN:headline -->
| Model | Test 1 WER (%) | Test 1 95% CI (%) | Test 2 WER (%) | Test 3 WER (%) | Test 4 WER (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Whisper-small 0h | 40.86 | [37.93, 45.05] | 28.01 | 75.87 | 106.82 |
| Whisper-small Full | 19.57 | [18.61, 20.53] | 31.44 | 73.08 | 86.23 |
| ArTST 0-shot | 119.82 | [108.40, 131.89] | 17.76 | 80.70 | 293.28 |
| ArTST Full | 14.98 | [14.10, 15.87] | 17.56 | 60.98 | 94.23 |

Source: `results/comparison/all_metrics.csv` (greedy decoding).
<!-- END:headline -->

<!-- BEGIN:paired -->
| Test Set | Whisper-small Full (%) | ArTST Full (%) | Delta WER (pp) | 95% Paired CI (pp) | P(Whisper < ArTST) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Test 1 (CV-18) | 19.57 | 14.98 | +4.59 | [3.80, 5.34] | 0.000 |
| Test 2 (FLEURS) | 31.44 | 17.56 | +13.88 | [12.57, 15.22] | 0.000 |
| Test 3 (MGB-3) | 73.08 | 60.98 | +12.10 | [10.21, 14.57] | 0.000 |

Source: `results/comparison/paired_tests.json` (1,000 paired bootstrap resamples, seed 42; positive Delta = Whisper higher WER).
<!-- END:paired -->

![Grouped bar chart comparing headline Whisper and ArTST models across Tests 1 to 4](../results/figures/model_comparison_bars.png)

*Figure 4. Greedy WER (%) with 95% bootstrap CIs across Tests 1–4 for the four headline models.*

At Full, ArTST reached 14.98% (14.10–15.87) on Test 1 versus 19.57% (18.61–20.53) for Whisper-small Full, a paired-bootstrap gap of +4.59 pp (95% CI 3.80–5.34, `P(Whisper < ArTST) = 0.000`). On the 2,099 unseen prompts, the point difference was 5.46 pp (21.40% vs 15.94%; no paired CI computed, finding I9), while on 385 seen prompts the models converged (10.89% vs 10.43%). Caveat: this advantage reflects Arabic-pretrained, MGB-2-adapted `MBZUAI/artst_asr` trained with cross-entropy (D5, D6) against multilingual `whisper-small`, and zero-shot reliability favoured Whisper 0h (40.86%) over degenerate ArTST 0-shot (119.82%).

### 5.3 Cross-Domain Generalisation: Tests 2–4

Does CV-18 MSA fine-tuning transfer to accented MSA (Test 2) and spontaneous dialects (Tests 3–4)? Table 7 and Figure 5 show cross-domain greedy WER and per-country Casablanca scores.

<!-- BEGIN:casablanca -->
| Country | Whisper-small 0h (%) | Whisper-small Full (%) | ArTST 0-shot (%) | ArTST Full (%) |
| :--- | ---: | ---: | ---: | ---: |
| Algeria | 127.32 | 90.88 | 420.92 | 106.02 |
| Egypt | 104.90 | 79.17 | 300.86 | 100.11 |
| Jordan | 61.88 | 69.24 | 202.12 | 75.39 |
| Mauritania | 150.67 | 97.79 | 362.22 | 99.89 |
| Morocco | 144.18 | 97.91 | 316.79 | 102.91 |
| Palestine | 65.59 | 78.75 | 182.13 | 81.41 |
| UAE | 91.07 | 80.07 | 260.94 | 84.28 |
| Yemen | 90.71 | 92.09 | 288.09 | 100.30 |
| Overall (corpus) | 106.82 | 86.23 | 293.28 | 94.23 |

Source: `results/{whisper,artst}/*/test_4_casablanca__greedy.json` (greedy decoding).
<!-- END:casablanca -->

![Cross-domain dialect gap across Tests 1 to 4 and Casablanca country heatmap](../results/figures/dialect_gap.png)

*Figure 5. Left: greedy WER from Test 1 to Test 4. Right: Casablanca 8-country greedy WER (n = 3,468) with colour scale capped at 150%.*

On Test 2 (FLEURS), fine-tuning Whisper-small on CV-18 increased greedy WER by 3.43 pp (28.01% to 31.44%, rising to 34.01% at 1h), reflecting domain forgetting from 23 training speakers; ArTST started strong from MGB-2 pre-fine-tuning (17.76%) and held 17.56% at Full (paired Delta +13.88 pp, CI 12.57–15.22). On Test 3 (MGB-3 Egyptian), WER fell by 2.79 pp for Whisper (75.87% to 73.08%) and by 19.72 pp for ArTST (80.70% to 60.98%; paired Delta +12.10 pp, CI 10.21–14.57). On Test 4 (Casablanca), Whisper-small Full outperformed ArTST Full in every country (overall 86.23% vs 94.23%; Jordan 69.24% vs 75.39% to Morocco 97.91% / Algeria 106.02%). Caveat: no model handles spontaneous dialects adequately — every fine-tuned model exceeds 60% WER on Test 3 and 69% on every Casablanca country.

### 5.4 Greedy vs Beam Search Decoding

Does beam search consistently reduce WER, and is `beam_10` worth its cost on ArTST? Table 8 and Figure 6 compare greedy, `beam_5`, and `beam_10` across Tests 1 and 2.

<!-- BEGIN:decoding -->
| Model | T1 Greedy (%) | T1 Beam-5 (%) | T1 B5 - G (pp) | T1 Beam-10 (%) | T2 Greedy (%) | T2 Beam-5 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper-small 0h | 40.86 | 46.08 | +5.22 | – | 28.01 | 25.77 |
| Whisper-small 1h | 31.86 | 30.00 | -1.86 | – | 34.01 | 32.53 |
| Whisper-small 2h | 29.85 | 28.24 | -1.61 | – | 33.77 | 32.11 |
| Whisper-small 4h | 27.33 | 28.56 | +1.23 | – | 34.33 | 33.06 |
| Whisper-small 8h | 25.99 | 24.75 | -1.24 | – | 33.65 | 32.28 |
| Whisper-small 16h | 22.32 | 22.95 | +0.63 | – | 32.95 | 31.17 |
| Whisper-small Full | 19.57 | 20.42 | +0.85 | – | 31.44 | 30.02 |
| ArTST 0-shot | 119.82 | 80.79 | -39.03 | – | 17.76 | 14.13 |
| ArTST Full | 14.98 | 14.46 | -0.52 | 14.40 | 17.56 | 17.09 |

Source: `results/comparison/all_metrics.csv`.
<!-- END:decoding -->

![Decoding ablation comparing greedy, beam_5, and beam_10 on Test 1](../results/figures/decoding_ablation_test1.png)

*Figure 6. Decoding ablation on Test 1 (n = 2,484, 95% CIs) comparing greedy, `beam_5`, and `beam_10` (ArTST Full only).*

For Whisper-small on Test 1, `beam_5` was inconsistent: WER decreased on 1h (-1.86 pp), 2h (-1.61 pp), and 8h (-1.24 pp), but increased on 0h (+5.22 pp), 4h (+1.23 pp), 16h (+0.63 pp), and Full (+0.85 pp, 19.57% to 20.42%, with Test 1 insertions rising from 129 to 348). On Test 2, however, `beam_5` lowered Whisper WER on every checkpoint (-1.27 to -2.24 pp). For ArTST Full, `beam_5` delivered modest, consistent gains (-0.52 pp on Test 1 to 14.46%; -0.47 pp on Test 2 to 17.09%), while `beam_10` added only 0.06 pp (14.40%). On degenerate ArTST 0-shot, `beam_5` cut Test 1 WER by 39.03 pp (119.82% to 80.79%) and Test 3 by 20.23 pp (80.70% to 60.47%). Caveat: `beam_5` was not run on Test 4, and `beam_10` was run on Test 1 for `artst_full` only.

### 5.5 Error Composition and Output Degeneration

What error types dominate Test 1 WER, and how often do models degenerate? Tables 9–10 and Figure 7 report Test 1 S/D/I rates (12,588 reference words) and cross-domain hallucination metrics.

<!-- BEGIN:errors_t1 -->
| Model | Sub | Sub (%) | Del | Del (%) | Ins | Ins (%) | Total WER (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper-small 0h | 4,139 | 32.88 | 412 | 3.27 | 593 | 4.71 | 40.86 |
| Whisper-small Full | 2,170 | 17.24 | 165 | 1.31 | 129 | 1.02 | 19.57 |
| ArTST 0-shot | 2,991 | 23.76 | 251 | 1.99 | 11,841 | 94.07 | 119.82 |
| ArTST Full | 1,639 | 13.02 | 117 | 0.93 | 130 | 1.03 | 14.98 |

Source: `results/comparison/seen_unseen_t1.csv` (group `all`, n_ref_words = 12,588, Test 1 greedy).
<!-- END:errors_t1 -->

<!-- BEGIN:halluc -->
| Model | Test Set | WER > 100% (%) | Len Ratio > 3x (%) | Repeated 3-gram (%) | Empty Preds |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Whisper-small 0h | Test 1 (CV-18) | 2.58 | 0.08 | 0.04 | 0 |
| Whisper-small 0h | Test 2 (FLEURS) | 0.00 | 0.00 | 0.00 | 0 |
| Whisper-small 0h | Test 3 (MGB-3) | 2.23 | 1.87 | 1.22 | 0 |
| Whisper-small 0h | Test 4 (Casablanca) | 6.17 | 2.48 | 1.99 | 0 |
| Whisper-small Full | Test 1 (CV-18) | 0.32 | 0.00 | 0.00 | 0 |
| Whisper-small Full | Test 2 (FLEURS) | 0.00 | 0.00 | 0.00 | 0 |
| Whisper-small Full | Test 3 (MGB-3) | 0.97 | 0.36 | 0.16 | 0 |
| Whisper-small Full | Test 4 (Casablanca) | 2.83 | 0.32 | 0.17 | 0 |
| ArTST 0-shot | Test 1 (CV-18) | 23.59 | 6.60 | 3.38 | 0 |
| ArTST 0-shot | Test 2 (FLEURS) | 1.64 | 0.93 | 0.00 | 0 |
| ArTST 0-shot | Test 3 (MGB-3) | 9.73 | 6.97 | 3.97 | 0 |
| ArTST 0-shot | Test 4 (Casablanca) | 41.52 | 30.33 | 17.39 | 0 |
| ArTST Full | Test 1 (CV-18) | 0.28 | 0.00 | 0.00 | 0 |
| ArTST Full | Test 2 (FLEURS) | 0.00 | 0.00 | 0.00 | 0 |
| ArTST Full | Test 3 (MGB-3) | 1.22 | 0.32 | 0.20 | 0 |
| ArTST Full | Test 4 (Casablanca) | 5.57 | 1.41 | 0.95 | 0 |

Source: `results/comparison/hallucination.csv` (greedy decoding).
<!-- END:halluc -->

![Stacked WER error composition on Test 1 for headline models](../results/figures/error_composition_test1.png)

*Figure 7. Stacked substitution, deletion, and insertion rates on Test 1 greedy (n = 2,484 clips, 12,588 reference words) from `seen_unseen_t1.csv`.*

Substitutions dominate both fine-tuned models on Test 1: Whisper-small Full had 2,170 substitutions (17.24%), 165 deletions (1.31%), and 129 insertions (1.02%), while ArTST Full had 1,639 (13.02%), 117 (0.93%), and 130 (1.03%), with zero empty predictions, zero repeated 3-gram loops on Tests 1–2, and Test 1 WER > 100% clips at 0.32% and 0.28%. By contrast, ArTST 0-shot suffered severe insertion degeneration on Test 1 (11,841 insertions = 94.07 pp of 119.82% WER; 23.59% clips > 100% WER; 6.60% length ratio > 3x; 3.38% repeated 3-grams) and Test 4 (293.28% WER; 30.33% > 3x length; 17.39% repeated 3-grams), while remaining clean on FLEURS (17.76%). Caveat: the cause of ArTST 0-shot degeneration was **not investigated**; untested hypotheses include acoustic mismatch between short crowd-sourced CV-18 clips and MGB-2 broadcast speech, greedy EOS miscalibration, or character repetition feedback at `max_length = 450`. Never treat 119.82% as ArTST's capability.

### 5.6 Demographic Fairness on Test 1

How does Test 1 WER vary by manifest gender and age labels? Table 11 and Figure 8 report speaker-clustered 95% bootstrap CIs preserving exact manifest labels.

<!-- BEGIN:fairness -->
| Dimension | Manifest Group | Clips | Speakers | Whisper Full WER [95% CI] | ArTST Full WER [95% CI] | n < 30 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| Gender | `female_feminine` | 389 | 63 | 15.24 [12.66, 18.28] | 12.03 [9.74, 14.76] | No |
| Gender | `male_masculine` | 1,061 | 218 | 19.85 [17.31, 22.58] | 14.80 [12.64, 17.05] | No |
| Gender | `unknown` | 1,034 | 399 | 21.11 [19.10, 23.17] | 16.42 [14.59, 18.42] | No |
| Age | `teens` | 111 | 21 | 28.54 [18.98, 41.45] | 22.55 [14.13, 32.89] | No |
| Age | `twenties` | 871 | 177 | 18.67 [16.18, 21.60] | 14.20 [12.19, 16.38] | No |
| Age | `thirties` | 372 | 64 | 16.64 [13.64, 20.20] | 12.13 [9.52, 15.13] | No |
| Age | `fourties` | 76 | 19 | 15.94 [11.08, 26.26] | 12.34 [8.79, 18.93] | No |
| Age | `fifties` | 6 | 2 | 17.50 [0.00, 21.21] | 12.50 [12.12, 14.29] | Yes |
| Age | `sixties` | 14 | 1 | 33.33 [33.33, 33.33] | 24.00 [24.00, 24.00] | Yes |
| Age | `nineties` | 1 | 1 | 16.67 [16.67, 16.67] | 0.00 [0.00, 0.00] | Yes |
| Age | `unknown` | 1,033 | 397 | 20.68 [18.74, 22.92] | 16.10 [14.32, 18.10] | No |

Source: `results/comparison/fairness_t1.csv` (Test 1 greedy, speaker-clustered 95% CIs; actual manifest labels preserved).
<!-- END:fairness -->

![Test 1 demographic fairness breakdown by gender and age for Whisper-small Full](../results/figures/fairness_t1.png)

*Figure 8. Test 1 greedy WER by manifest gender and age for Whisper-small Full (speaker-clustered 95% CIs; hatched bars marked `*` have n < 30).*

Point estimates for both fine-tuned models are lowest for `female_feminine` (Whisper 15.24%, CI 12.66–18.28; ArTST 12.03%, 9.74–14.76), higher for `male_masculine` (19.85%, 17.31–22.58; ArTST 14.80%, 12.64–17.05), and highest for `unknown` (21.11%; ArTST 16.42%), but female and male 95% CIs overlap in both models. Among age groups with n >= 30, `teens` (111 clips, 21 speakers) had the highest point WER (Whisper 28.54%, CI 18.98–41.45; ArTST 22.55%, 14.13–32.89), while `twenties`–`fourties` clustered at 15.94–18.67% (Whisper) and 12.13–14.20% (ArTST). Caveat: no causal bias conclusion is valid because 70.46% of training clips (20,014/28,407) and 41.63% of Test 1 clips (1,034/2,484) have `unknown` gender, and `fifties` (6 clips), `sixties` (14, 1 speaker), and `nineties` (1) fall far below n = 30.

### 5.7 Inference Latency and Real-Time Factor

What is the batch-1 inference cost on an A100 40 GB (`bf16`)? Table 12 and Figure 9 report latency over 100 Test 1 clips (`mean_audio_sec = 4.13 s`, 5 warmup clips).

<!-- BEGIN:latency -->
| Model | Decoding | Mean (s) | Median (s) | p95 (s) | RTF |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Whisper-small 0h | Greedy | 0.197 | 0.190 | 0.332 | 0.048 |
| Whisper-small 0h | Beam-5 | 0.265 | 0.254 | 0.458 | 0.064 |
| Whisper-small Full | Greedy | 0.182 | 0.177 | 0.314 | 0.044 |
| Whisper-small Full | Beam-5 | 0.246 | 0.238 | 0.400 | 0.060 |
| ArTST 0-shot | Greedy | 0.509 | 0.233 | 3.385 | 0.123 |
| ArTST 0-shot | Beam-5 | 0.374 | 0.296 | 0.517 | 0.091 |
| ArTST Full | Greedy | 0.220 | 0.218 | 0.381 | 0.053 |
| ArTST Full | Beam-5 | 0.277 | 0.268 | 0.472 | 0.067 |

Source: `results/comparison/latency_*.json` (batch 1, A100 40 GB, bf16, 100 Test-1 clips, 5 warmup clips; mean audio 4.13 s).
<!-- END:latency -->

![Batch-1 latency bars and WER-vs-latency scatter on Test 1](../results/figures/latency_comparison.png)

*Figure 9. Batch-1 latency and RTF (left) and Test 1 greedy WER vs batch-1 latency (right) on A100 40 GB, bf16 (100 Test 1 clips).*

Under greedy decoding, Whisper-small Full was fastest at 0.182 s/clip (p95 0.314 s, RTF 0.044, 22.7x faster than real time), followed by Whisper-small 0h (0.197 s) and ArTST Full (0.220 s, p95 0.381 s, RTF 0.053, 18.8x faster than real time). `beam_5` increased mean latency by 35.1% relative for Whisper-small Full (0.246 s) and 26.1% relative for ArTST Full (0.277 s). ArTST 0-shot averaged 0.509 s with p95 3.385 s from runaway generation hitting `max_length = 450`; `beam_5` cut its mean to 0.374 s (p95 0.517 s). Caveat: single GPU (A100 40 GB), single dtype (`bf16`), and 100 clips <= 15 s.

## 6. Discussion

Ordered by evidence strength: (1) **Strongest (paired CIs):** under our CV-18 protocol, `artst_full` outperformed `whisper_small_full` on Test 1 (+4.59 pp, CI 3.80–5.34), Test 2 (+13.88 pp, CI 12.57–15.22), and Test 3 (+12.10 pp, CI 10.21–14.57), while Whisper-small Full beat ArTST Full on Test 4 Casablanca (86.23% vs 94.23%) and was 0.038 s/clip faster at batch-1 greedy inference. (2) **Strong (scaling & forgetting):** Whisper N-shot reduced Test 1 WER by 21.29 pp (20.99 pp on unseen prompts; 9.00 pp in hour 1) but raised FLEURS WER by 3.43 pp. (3) **Moderate (decoding):** `beam_5` helped ArTST Full modestly (-0.52/-0.47 pp at +26.1% relative latency), was mixed on Whisper Test 1, and `beam_10` added only 0.06 pp. (4) **Inconclusive:** demographic gaps had overlapping gender CIs and sparse labels; ArTST 0-shot degeneration remains uninvestigated.

**Relation to Phase 1 papers:** Our Track A curve qualitatively reproduces Talafha et al.'s (2023) steep few-shot gain and single-domain cross-corpus trade-off, and Track B aligns qualitatively with Toyin et al.'s (2023) strong MSA/Egyptian fine-tuning (their paper reported 12.6% WER on MGB-2 with fairseq CTC). Absolute WERs are **not comparable** with either paper due to model scale (`whisper-small` vs `large-v2`), corpus/normaliser differences, MGB-2 pre-fine-tuning (D6), CE vs CTC (D5), and absence of KenLM fusion.

## 7. Limitations

1. **Single seed & no augmentation ablation (I6):** All runs used seed 42; `whisper_1h_seed43/44` and `whisper_4h_noaug` were not run, so we make no claim on seed stability or augmentation benefit.
2. **23 training speakers & 15.50% prompt overlap:** All N-shot budgets share 23 speakers (vs 642 in Test 1), and 385/2,484 Test 1 prompts appear in training; always quote unseen-prompt WER (21.40% Whisper Full, 15.94% ArTST Full) alongside headline Test 1 WER.
3. **ArTST initialisation & objective (D5, D6):** `MBZUAI/artst_asr` is MGB-2 fine-tuned and uses HF cross-entropy rather than fairseq CTC.
4. **Data & logging caveats (I1, I2, I4, I7):** Whisper `train_summary.json` logged identical `val_full_wer`, `best_val_mini_wer`, and `train_probe_wer` (and `artst_full_lr2e5` logged identical `val_full`/`probe`), so Table 2 reports only `best_val_mini_wer`; `all_metrics.csv` stored 0 for missing S/D/I rows (printed as `–` in Appendix A); Test 3 has 2,466 clips after dropping 1 invalid clip; latency covers one GPU (`A100 40 GB`, `bf16`, 100 clips) with no LM fusion; 70.46% of train gender labels are `unknown` and three Test 1 age groups have n < 30.

## 8. Reproducibility and Artifacts

All runs executed on Google Colab Pro with seed 42 (`torch 2.14.1+cu130`, `transformers 4.57.6`, `datasets 3.6.0`). Benchmark JSONs record commits `2a21e92` (Track A), `707f2e6` (Track B), `7c75c00` (latency), and `rebuilt_from_drive` (Drive JSONL rebuilds). Full environment setup, verification, evaluation, and retraining commands are maintained in the repository `README.md`.

- [GitHub repository](https://github.com/Eng-Abanoub-Soliman/Arabic_ASR_N-Shot-vs-ArTST) · [Google Drive root](https://drive.google.com/drive/folders/14P2nQYOCPEHj9o39mOj2wJ2-1YTlWlDN) · [Checkpoints](https://drive.google.com/drive/folders/1NHv9SS98zd40RFqsNnm3MF1Lyaf3QLg4) · [Predictions](https://drive.google.com/drive/folders/1QPXkZg_5seftJ6oPjMGSMu1D4Ab7R3zW) · [Deliverables](https://drive.google.com/drive/folders/19UzPOMqwNBaN_DNHEVwIqnGGlkf_hxMe)

## References

1. B. Talafha, A. Waheed, and M. Abdul-Mageed, "N-Shot Benchmarking of Whisper on Diverse Arabic Speech Recognition," in *Proc. Interspeech 2023*, Dublin, Ireland, 2023, pp. 5092–5096. [DOI: 10.21437/Interspeech.2023-1044](https://doi.org/10.21437/Interspeech.2023-1044)
2. H. Toyin, A. Djanibekov, A. Kulkarni, and H. Aldarmaki, "ArTST: Arabic Text and Speech Transformer," in *Proc. ArabicNLP 2023*, Singapore, 2023, pp. 41–51. [ACL Anthology: 2023.arabicnlp-1.5](https://aclanthology.org/2023.arabicnlp-1.5)
3. A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," in *Proc. ICML 2023*, PMLR 202, pp. 28492–28518. [Model: openai/whisper-small](https://huggingface.co/openai/whisper-small)
4. J. Ao et al., "SpeechT5: Unified-Modal Encoder-Decoder Pre-Training for Spoken Language Processing," in *Proc. ACL 2022*, pp. 5723–5738. [Model: MBZUAI/artst_asr](https://huggingface.co/MBZUAI/artst_asr)
5. R. Ardila et al., "Common Voice: A Massively-Multilingual Speech Corpus," in *Proc. LREC 2020*, pp. 4218–4222. [Dataset: common-voice-18-arabic](https://huggingface.co/datasets/MohamedRashad/common-voice-18-arabic)
6. A. Conneau et al., "FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech," in *Proc. IEEE SLT 2022*, pp. 798–805. [Dataset: google/fleurs](https://huggingface.co/datasets/google/fleurs)
7. A. Ali, S. Vogel, and S. Renals, "Speech Recognition Challenge in the Wild: Arabic MGB-3," in *Proc. IEEE ASRU 2017*, pp. 316–322. [Dataset: MGB-3-Arabic](https://huggingface.co/datasets/MohamedRashad/MGB-3-Arabic)
8. B. Talafha et al., "Casablanca: Data and Models for Multidialectal Arabic Speech Recognition," in *Proc. EMNLP 2024*, 2024. [Dataset: UBC-NLP/Casablanca](https://huggingface.co/datasets/UBC-NLP/Casablanca)

## Appendix A: Full Benchmark Matrix

<!-- BEGIN:appendix_all -->
| Model | Test Set | Mode | WER (%) | 95% CI (%) | CER (%) | Clips | Sub | Del | Ins |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper-small 0h | Test 1 (CV-18) | greedy | 40.86 | [37.93, 45.05] | 18.17 | 2,484 | – | – | – |
| Whisper-small 0h | Test 1 (CV-18) | beam_5 | 46.08 | [39.68, 53.49] | 26.54 | 2,484 | – | – | – |
| Whisper-small 0h | Test 2 (FLEURS) | greedy | 28.01 | [26.40, 29.75] | 8.60 | 428 | – | – | – |
| Whisper-small 0h | Test 2 (FLEURS) | beam_5 | 25.77 | [24.15, 27.49] | 9.25 | 428 | – | – | – |
| Whisper-small 0h | Test 3 (MGB-3) | greedy | 75.87 | [71.69, 80.64] | 45.91 | 2,466 | – | – | – |
| Whisper-small 0h | Test 3 (MGB-3) | beam_5 | 76.93 | [72.25, 82.36] | 49.84 | 2,466 | – | – | – |
| Whisper-small 0h | Test 4 (Casablanca) | greedy | 106.82 | [100.04, 113.97] | 69.00 | 3,468 | – | – | – |
| Whisper-small 1h | Test 1 (CV-18) | greedy | 31.86 | [30.76, 32.92] | 9.86 | 2,484 | – | – | – |
| Whisper-small 1h | Test 1 (CV-18) | beam_5 | 30.00 | [28.93, 31.02] | 9.16 | 2,484 | – | – | – |
| Whisper-small 1h | Test 2 (FLEURS) | greedy | 34.01 | [32.04, 35.82] | 10.92 | 428 | – | – | – |
| Whisper-small 1h | Test 2 (FLEURS) | beam_5 | 32.53 | [30.74, 34.36] | 10.29 | 428 | – | – | – |
| Whisper-small 1h | Test 3 (MGB-3) | greedy | 67.47 | [65.83, 69.59] | 34.38 | 2,466 | – | – | – |
| Whisper-small 1h | Test 3 (MGB-3) | beam_5 | 67.74 | [65.42, 70.16] | 36.29 | 2,466 | – | – | – |
| Whisper-small 1h | Test 4 (Casablanca) | greedy | 82.79 | [80.69, 85.13] | 41.89 | 3,468 | – | – | – |
| Whisper-small 2h | Test 1 (CV-18) | greedy | 29.85 | [28.79, 30.92] | 9.12 | 2,484 | – | – | – |
| Whisper-small 2h | Test 1 (CV-18) | beam_5 | 28.24 | [27.21, 29.30] | 9.02 | 2,484 | – | – | – |
| Whisper-small 2h | Test 2 (FLEURS) | greedy | 33.77 | [31.84, 35.58] | 10.81 | 428 | – | – | – |
| Whisper-small 2h | Test 2 (FLEURS) | beam_5 | 32.11 | [30.21, 33.92] | 10.25 | 428 | – | – | – |
| Whisper-small 2h | Test 3 (MGB-3) | greedy | 70.95 | [68.27, 74.04] | 35.59 | 2,466 | – | – | – |
| Whisper-small 2h | Test 3 (MGB-3) | beam_5 | 71.43 | [68.62, 74.29] | 38.96 | 2,466 | – | – | – |
| Whisper-small 2h | Test 4 (Casablanca) | greedy | 83.86 | [81.37, 86.56] | 42.43 | 3,468 | – | – | – |
| Whisper-small 4h | Test 1 (CV-18) | greedy | 27.33 | [26.26, 28.39] | 8.40 | 2,484 | – | – | – |
| Whisper-small 4h | Test 1 (CV-18) | beam_5 | 28.56 | [25.58, 33.19] | 10.54 | 2,484 | – | – | – |
| Whisper-small 4h | Test 2 (FLEURS) | greedy | 34.33 | [32.44, 36.17] | 11.03 | 428 | – | – | – |
| Whisper-small 4h | Test 2 (FLEURS) | beam_5 | 33.06 | [31.15, 34.93] | 10.70 | 428 | – | – | – |
| Whisper-small 4h | Test 3 (MGB-3) | greedy | 72.52 | [70.11, 75.34] | 36.69 | 2,466 | – | – | – |
| Whisper-small 4h | Test 3 (MGB-3) | beam_5 | 73.11 | [70.37, 76.44] | 38.94 | 2,466 | – | – | – |
| Whisper-small 4h | Test 4 (Casablanca) | greedy | 85.28 | [82.59, 88.69] | 44.51 | 3,468 | – | – | – |
| Whisper-small 8h | Test 1 (CV-18) | greedy | 25.99 | [24.91, 27.05] | 7.86 | 2,484 | – | – | – |
| Whisper-small 8h | Test 1 (CV-18) | beam_5 | 24.75 | [23.69, 25.74] | 7.39 | 2,484 | – | – | – |
| Whisper-small 8h | Test 2 (FLEURS) | greedy | 33.65 | [31.82, 35.45] | 10.93 | 428 | – | – | – |
| Whisper-small 8h | Test 2 (FLEURS) | beam_5 | 32.28 | [30.41, 34.12] | 10.50 | 428 | – | – | – |
| Whisper-small 8h | Test 3 (MGB-3) | greedy | 68.93 | [67.51, 70.98] | 33.43 | 2,466 | – | – | – |
| Whisper-small 8h | Test 3 (MGB-3) | beam_5 | 68.20 | [66.50, 70.09] | 34.31 | 2,466 | – | – | – |
| Whisper-small 8h | Test 4 (Casablanca) | greedy | 82.08 | [80.57, 83.99] | 41.96 | 3,468 | – | – | – |
| Whisper-small 16h | Test 1 (CV-18) | greedy | 22.32 | [21.34, 23.25] | 6.83 | 2,484 | 2,463 | 185 | 162 |
| Whisper-small 16h | Test 1 (CV-18) | beam_5 | 22.95 | [20.46, 26.88] | 7.80 | 2,484 | – | – | – |
| Whisper-small 16h | Test 2 (FLEURS) | greedy | 32.95 | [31.08, 34.81] | 10.74 | 428 | 2,313 | 109 | 210 |
| Whisper-small 16h | Test 2 (FLEURS) | beam_5 | 31.17 | [29.28, 33.02] | 10.15 | 428 | – | – | – |
| Whisper-small 16h | Test 3 (MGB-3) | greedy | 71.20 | [69.44, 73.25] | 35.19 | 2,466 | 22,252 | 8,679 | 1,596 |
| Whisper-small 16h | Test 3 (MGB-3) | beam_5 | 72.71 | [69.46, 76.41] | 36.71 | 2,466 | – | – | – |
| Whisper-small 16h | Test 4 (Casablanca) | greedy | 86.23 | [83.19, 90.10] | 44.75 | 3,468 | – | – | – |
| Whisper-small Full | Test 1 (CV-18) | greedy | 19.57 | [18.61, 20.53] | 6.00 | 2,484 | 2,170 | 165 | 129 |
| Whisper-small Full | Test 1 (CV-18) | beam_5 | 20.42 | [17.96, 24.30] | 7.06 | 2,484 | 2,068 | 155 | 348 |
| Whisper-small Full | Test 2 (FLEURS) | greedy | 31.44 | [29.48, 33.49] | 10.27 | 428 | 2,198 | 114 | 200 |
| Whisper-small Full | Test 2 (FLEURS) | beam_5 | 30.02 | [28.06, 31.92] | 9.77 | 428 | 2,096 | 111 | 191 |
| Whisper-small Full | Test 3 (MGB-3) | greedy | 73.08 | [71.25, 75.36] | 36.76 | 2,466 | 22,279 | 9,487 | 1,617 |
| Whisper-small Full | Test 3 (MGB-3) | beam_5 | 73.79 | [71.26, 76.45] | 38.59 | 2,466 | 21,981 | 8,868 | 2,857 |
| Whisper-small Full | Test 4 (Casablanca) | greedy | 86.23 | [83.30, 89.61] | 46.15 | 3,468 | – | – | – |
| ArTST 0-shot | Test 1 (CV-18) | greedy | 119.82 | [108.40, 131.89] | 108.11 | 2,484 | 2,991 | 251 | 11,841 |
| ArTST 0-shot | Test 1 (CV-18) | beam_5 | 80.79 | [73.77, 89.12] | 65.37 | 2,484 | 2,902 | 233 | 7,035 |
| ArTST 0-shot | Test 2 (FLEURS) | greedy | 17.76 | [14.36, 21.34] | 9.39 | 428 | 858 | 101 | 460 |
| ArTST 0-shot | Test 2 (FLEURS) | beam_5 | 14.13 | [12.44, 15.87] | 5.93 | 428 | 815 | 106 | 208 |
| ArTST 0-shot | Test 3 (MGB-3) | greedy | 80.70 | [75.98, 85.88] | 51.95 | 2,466 | 16,512 | 4,724 | 15,628 |
| ArTST 0-shot | Test 3 (MGB-3) | beam_5 | 60.47 | [57.58, 63.40] | 35.69 | 2,466 | 15,501 | 4,856 | 7,266 |
| ArTST 0-shot | Test 4 (Casablanca) | greedy | 293.28 | [280.12, 306.98] | 272.52 | 3,468 | – | – | – |
| ArTST Full | Test 1 (CV-18) | greedy | 14.98 | [14.10, 15.87] | 5.23 | 2,484 | 1,639 | 117 | 130 |
| ArTST Full | Test 1 (CV-18) | beam_5 | 14.46 | [13.60, 15.31] | 5.01 | 2,484 | 1,579 | 116 | 125 |
| ArTST Full | Test 1 (CV-18) | beam_10 | 14.40 | [13.53, 15.30] | 5.01 | 2,484 | 1,573 | 113 | 127 |
| ArTST Full | Test 2 (FLEURS) | greedy | 17.56 | [16.01, 19.20] | 6.46 | 428 | 1,168 | 91 | 144 |
| ArTST Full | Test 2 (FLEURS) | beam_5 | 17.09 | [15.59, 18.69] | 6.36 | 428 | 1,133 | 93 | 139 |
| ArTST Full | Test 3 (MGB-3) | greedy | 60.98 | [59.82, 62.19] | 29.70 | 2,466 | 19,435 | 7,272 | 1,149 |
| ArTST Full | Test 3 (MGB-3) | beam_5 | 60.49 | [59.19, 61.74] | 29.77 | 2,466 | 18,944 | 7,301 | 1,387 |
| ArTST Full | Test 4 (Casablanca) | greedy | 94.23 | [91.40, 97.48] | 57.17 | 3,468 | – | – | – |

Source: `results/comparison/all_metrics.csv`. S/D/I cells show `–` where `n_ref_words == 0` in the aggregated CSV.
<!-- END:appendix_all -->

## Appendix B: Casablanca Per-Country WER Across All Nine Models

<!-- BEGIN:casablanca_all -->
| Country | W-0h (%) | W-1h (%) | W-2h (%) | W-4h (%) | W-8h (%) | W-16h (%) | W-Full (%) | A-0s (%) | A-Full (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Algeria | 127.32 | 97.18 | 95.89 | 90.50 | 96.36 | 95.06 | 90.88 | 420.92 | 106.02 |
| Egypt | 104.90 | 76.15 | 79.93 | 77.18 | 78.46 | 78.35 | 79.17 | 300.86 | 100.11 |
| Jordan | 61.88 | 65.46 | 65.79 | 66.59 | 67.51 | 71.23 | 69.24 | 202.12 | 75.39 |
| Mauritania | 150.67 | 95.84 | 94.72 | 108.09 | 90.49 | 103.84 | 97.79 | 362.22 | 99.89 |
| Morocco | 144.18 | 93.81 | 95.57 | 93.86 | 92.02 | 93.48 | 97.91 | 316.79 | 102.91 |
| Palestine | 65.59 | 72.54 | 75.38 | 76.48 | 73.16 | 87.55 | 78.75 | 182.13 | 81.41 |
| UAE | 91.07 | 76.88 | 77.82 | 78.41 | 77.49 | 74.83 | 80.07 | 260.94 | 84.28 |
| Yemen | 90.71 | 80.67 | 81.53 | 86.24 | 77.90 | 81.87 | 92.09 | 288.09 | 100.30 |
| Overall | 106.82 | 82.79 | 83.86 | 85.28 | 82.08 | 86.23 | 86.23 | 293.28 | 94.23 |

Source: `results/{whisper,artst}/*/test_4_casablanca__greedy.json` (greedy WER %).
<!-- END:casablanca_all -->

## Appendix C: Per-Run Training Configuration

<!-- BEGIN:training_settings -->
| Run | Base Checkpoint | LR | Eff. Batch | Max Epochs | Eval/Save Steps | Val Max Len | Frozen Front-End |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| whisper_1h | openai/whisper-small | 1e-05 | 32 (16x2) | 12 | 50 | 225 | Frozen conv1/conv2/pos |
| whisper_2h | openai/whisper-small | 1e-05 | 32 (16x2) | 10 | 100 | 225 | Frozen conv1/conv2/pos |
| whisper_4h | openai/whisper-small | 1e-05 | 32 (16x2) | 8 | 150 | 225 | Frozen conv1/conv2/pos |
| whisper_8h | openai/whisper-small | 1e-05 | 32 (16x2) | 6 | 200 | 225 | Frozen conv1/conv2/pos |
| whisper_16h | openai/whisper-small | 1e-05 | 32 (16x2) | 5 | 300 | 225 | Frozen conv1/conv2/pos |
| whisper_full | openai/whisper-small | 1e-05 | 32 (16x2) | 5 | 400 | 225 | Frozen conv1/conv2/pos |
| artst_full | MBZUAI/artst_asr | 5e-05 | 32 (16x2) | 6 | 300 | 200 | Frozen CNN feature enc. |
| artst_full_lr2e5 | MBZUAI/artst_asr | 2e-05 | 32 (16x2) | 6 | 300 | 200 | Frozen CNN feature enc. |

Source: `configs/whisper_config.yaml` and `configs/artst_config.yaml` (seed = 42, bf16, linear decay, warmup 10%, weight decay 0.01).
<!-- END:training_settings -->

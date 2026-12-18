# Phase 2 — Locked Dataset & Compute Contract (Shared Across Track A & Track B)

All experiments for **Paper 1 (N-Shot Whisper)** and **Paper 2 (ArTST)** MUST use the exact datasets, splits, sampling rate (`16 kHz` mono), duration filters (`1–15s` for training), and Arabic text normalization defined below.

## Compute & Persistence Environment
- **Primary Training Platform:** Google Colab Pro (`L4 24GB` recommended for Compute Unit efficiency, or `A100 40GB` for fastest full runs) with **High-RAM** and **`bf16`** precision.
- **Datasets (Direct in Colab):** Loaded directly from Hugging Face inside Colab into fast ephemeral local SSD (`/content/hf_cache/`) — **do NOT store raw audio datasets on Google Drive**.
- **Trained Checkpoints (Persistent on Google Drive):** Mounted at `/content/drive/MyDrive/Arabic_ASR_Phase2/checkpoints/` with `save_total_limit=2` and `resume_from_checkpoint=True` so checkpoints survive Colab disconnects and are shared across the team.
- **Code, Lightweight Manifests & Results (GitHub):** Locked split ID manifests (no audio bytes), code, metrics JSON/CSV, and charts committed to GitHub.
- **Local Machine (Optional Backup / Live Demo):** RTX 3070 Laptop (8 GB VRAM).

## Official Dataset Roles

| Role | Dataset & Hugging Face Repo ID | Official Split Used | Target Size | Variety / Purpose | Text Column |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Training (Full)** | `MohamedRashad/common-voice-18-arabic` | `train` | **Full filtered split (~25–30 hours, `1–15s` clips)** | Shared full training set for both Whisper and ArTST (far exceeds 10h minimum) | `sentence` |
| **N-Shot Subsets** | Sliced from the locked Full train set above | Subset of `train` | **1h, 2h, 4h, 8h, 16h** (+ Full) | Independent N-shot fine-tuning runs for Track A (exact Paper 1 schedule) | `sentence` |
| **Validation** | `MohamedRashad/common-voice-18-arabic` | `validation` | **2–3 hours** (or full filtered val split) | Checkpoint selection, early stopping, and hyperparameter tuning only | `sentence` |
| **Test 1 (In-Domain MSA)** | `MohamedRashad/common-voice-18-arabic` | `test` | **2–3 hours** (or full filtered test split) | Primary held-out MSA evaluation + gender/age fairness breakdown | `sentence` |
| **Test 2 (Accented MSA)** | `google/fleurs` (config: `ar_eg`) | `test` | Full split (~297 MB) | Zero-shot test on formal Arabic spoken with an Egyptian accent (Paper 1 test) | `transcription` |
| **Test 3 (Egyptian Dialect)** | `MohamedRashad/MGB-3-Arabic` | `test` | Full split (2,467 clips) | Zero-shot test on real conversational Egyptian YouTube speech | `text` |
| **Test 4 (Optional Bonus)** | `UBC-NLP/Casablanca` | `test` (8 country configs) | Sample ~30 min/dialect | Zero-shot 8-country dialect breakdown (`Egypt`, `Algeria`, `Jordan`, `Morocco`, `Mauritania`, `Palestine`, `UAE`, `Yemen`) | `transcription` |

## Supervisor Verification Notes (Mandatory Technical Guardrails)

1. **All 4 HF Repositories Verified:** All four repos and their target splits (`train`/`validation`/`test`) exist on Hugging Face.
2. **Sampling Rate Standardization:** `MohamedRashad/common-voice-18-arabic` ships at `48 kHz` — **must** be resampled to `16 kHz` mono for both Whisper and ArTST. (`MGB-3-Arabic`, `fleurs`, and `Casablanca` are `16 kHz`.)
3. **Exact Duration Logging:** Log the exact total duration (in hours) and clip count of the locked `Full` train, `validation`, and `Test 1–4` splits after `1–15s` filtering so every table in the report/slides cites verified numbers.
4. **Speaker-Disjoint Guarantee:** Verify `client_id` overlap = `0` between `train`, `validation`, and `test` before locking manifests.
5. **Independent N-Shot Runs:** Each N-shot subset (`1h`, `2h`, `4h`, `8h`, `16h`, `Full`) is trained **independently** from the base pretrained checkpoint (matching Paper 1's protocol) and evaluated on the exact same held-out test sets.
6. **`google/fleurs` Loader Note:** Pin `datasets>=2.19,<4.0` (or load from `revision="refs/convert/parquet"`) so `google/fleurs` loads cleanly without legacy script errors.
7. **Zero Data Leakage Rule:** `Test 1–4` are **strictly evaluation-only** and must never be used for training, early stopping, or hyperparameter tuning.

# PHASE2_PLAN.md — Planner's Architecture, Experiment Design & Execution Roadmap

**Project:** Speech Recognition System — Phase 2 (Alexandria University, Faculty of Engineering)
**Tracks:** A = Paper 1 N-Shot Whisper (`openai/whisper-small`) — Abanoub & Yousef · B = Paper 2 ArTST (`MBZUAI/artst_asr`) — Begad & Adham
**Defense:** Monday 21 Dec 2026 · **Execution window:** Fri 18 → Sun 20 Dec 2026 (Africa/Cairo, UTC+2)
**Status:** Planner output. **No implementation code lives here.** Builders implement exactly these signatures; the Reviewer checks the gates in §10.

> [!IMPORTANT]
> Locked inputs (do not edit): `docs/DATA_CONTRACT.md`, `docs/REPO_STRUCTURE.md`, `configs/data_config.yaml`, `results/manifests/*.csv`, `results/manifests_summary.json`, `src/common/*`.
> The only permitted edits to existing files are the **additive/explicit yaml deltas in §9**. Everything else is new files.

---

## 0. Executive Summary & Decision Log

| # | Decision | Why |
| :-- | :-- | :-- |
| D1 | **One evaluation stack, two model adapters.** Both `infer_*.py` expose the same `Transcriber` + `transcribe_audio` interface (§2.2); `benchmark_runner` never imports track internals. | Guarantees identical scoring/normalization → the Whisper-vs-ArTST comparison is controlled (Phase 1 explicitly warned cross-paper WER is not comparable). |
| D2 | **Train on `reference_norm`, score on normalized text, for both tracks.** | ArTST uses a character vocabulary built from diacritic-free text; raw diacritized CV sentences (e.g. Quranic ayat) would be `<unk>`-heavy. Same targets for both models = controlled. |
| D3 | **Early stopping & best-checkpoint selection on `val_mini`** = deterministic 1,000-clip subset of `cv18_val` (seed 42). Full `cv18_val` (2,442 clips, 62 spk) is scored once on the final best checkpoint. | Cuts in-loop eval cost ~60 % with no leakage (still `cv18_val`, Test 1–4 never touched). |
| D4 | **Effective batch = 32 for every run on every GPU** (A100: 16×2 no grad-ckpt; L4: 16×2 with grad-ckpt). | Hardware-independent optimization → runs from different Colab accounts are comparable. |
| D5 | **ArTST fine-tuning is cross-entropy seq2seq, not CTC.** HF `SpeechT5ForSpeechToText` has no CTC branch. | Phase 1 report describes CTC (original fairseq recipe). Must be disclosed as a deviation in the report/slides. |
| D6 | **ArTST "0-shot" ≠ "never saw Arabic ASR".** `MBZUAI/artst_asr` is *already fine-tuned on MGB-2* (ASR). "0-shot" here = *no Common Voice training*. | Honest framing; explains why ArTST-0 may already beat Whisper-0 on MSA. Report must say so. |
| D7 | **Label smoothing rejected.** | `Trainer` pops `labels` when a label smoother is used → Whisper/SpeechT5 `forward` then lacks `decoder_input_ids` and crashes. Not worth the risk in 3 days. |
| D8 | **All eval clips truncated to 30 s for both models** (counts logged). | FLEURS/MGB-3/Casablanca are not 1–15 s filtered; Whisper hard-truncates at 30 s, so ArTST is capped identically. |
| D9 | **Checkpoint hygiene (revised):** keep `save_total_limit=2` **and** a self-contained `final_best/` per run (model + processor/tokenizer + `trainer_state.json`). `cleanup_checkpoints` is **opt-in** (`--cleanup`, default off). | Drive is **2 TB** (confirmed) → no quota pressure; keeping `checkpoint-*` preserves resumability and post-hoc audits. |
| D10 | **Single training seed (42)** ⇒ CIs capture *test sampling* noise only, not *training-seed* noise. A seed-variance probe (S3) is scheduled as a stretch; otherwise differences < ~1.5 abs-WER between adjacent N-shot points must not be claimed as real. | Scientific honesty at the defense. |

### Assumptions (Reviewer verifies at G0)
- **A1 (confirmed)** 4 Colab Pro accounts run in parallel (A100 or L4) → up to **4 parallel sessions**. Compute-unit balance is checked in Colab's Resources panel; the whole plan needs roughly 30–80 units total (A100 ≈ 3–4 h of training; L4 ≈ 8–10 h) — *verify actual unit burn-rate on Friday*.
- **A2 (confirmed)** Shared Drive folder `Arabic_ASR_Phase2/` is accessible from all 4 accounts with **2 TB free** (G0 only checks write access + ≥ 100 GB free).
- **A3** `HF_TOKEN` is stored in Colab *Secrets* (avoids rate limits / gated repos).
- **A4** Manifests in `results/manifests/` are already merged to `main` (they are present in the repo today).

---

## 1. Ground Truth Snapshot (from `results/manifests_summary.json`)

| Split | Clips | Hours | Speakers | Role |
| :-- | --: | --: | --: | :-- |
| `cv18_train_full` | 28,407 | 32.396 | **23** | Training |
| `cv18_train_1h/2h/4h/8h/16h` | 839 / 1,704 / 3,456 / 6,959 / 13,980 | 0.999 / 1.999 / 3.999 / 7.999 / 15.999 | 23 each | N-shot (nested prefixes of shuffled Full; seed 42) |
| `cv18_val` | 2,442 | 3.000 | 62 | Early stopping / checkpoint selection |
| `cv18_val_mini` *(new, derived)* | 1,000 | ≈ 1.2 | ≈ 55–62 | In-loop eval (D3) |
| `cv18_test` (Test 1) | 2,484 | 2.999 | **642** | Final eval + fairness |
| Test 2 FLEURS `ar_eg` / Test 3 MGB-3 (2,467 clips) / Test 4 Casablanca (8 × ≤0.5 h) | — | log exact values Friday | — | Zero-shot cross-domain, eval-only |

**Data risks that drive the design**
1. **23 training speakers vs 642 test speakers** ⇒ speaker overfitting is the dominant failure mode. N-shot subsets differ in *hours*, **not** speaker diversity (all 23) — the N-shot curve will likely plateau earlier than Paper 1's; this confound **must be stated** in the analysis.
2. **Gender/age metadata is 70 % `unknown` in train** (20,014/28,407) and 42 % `unknown` in Test 1 → fairness analysis must report group sizes and flag small groups (`nineties`=1, `fifties`=6).
3. **CV 48 kHz MP3 → 16 kHz** is done by `Audio(sampling_rate=16000)` in `load_cv18_from_manifest`. Never re-resample.
4. **Sentence (prompt) overlap** between CV train and Test 1 is *not* covered by the speaker-disjoint check and is **15.50 % (Reviewer-verified on disk)**. G0 records it (`sentence_overlap_report`, §3.2) and `seen_unseen_breakdown` (§3.2, G7) reports Test-1 WER separately for *seen* vs *unseen* prompts — the headline Test-1 number is accompanied by the unseen-prompt number.

---

## 2. Cross-Module Interface Contracts (FROZEN — all Builders code against these)

### 2.1 Naming registry

| `model_name` (in JSONL/JSON) | yaml `run_name` | Checkpoint dir (`$CKPT = /content/drive/MyDrive/Arabic_ASR_Phase2/checkpoints`) | `train_hours` |
| :-- | :-- | :-- | --: |
| `whisper_small_0h` | `whisper_0h_zeroshot` | HF id `openai/whisper-small` | 0 |
| `whisper_small_1h` … `_16h` | `whisper_1h` … `whisper_16h` | `$CKPT/whisper_{N}h/final_best` | 1/2/4/8/16 |
| `whisper_small_full` | `whisper_full` | `$CKPT/whisper_full/final_best` | 32.396 |
| `artst_zeroshot` | `artst_zeroshot` | HF id `MBZUAI/artst_asr` | 0 |
| `artst_full` | `artst_full` | `$CKPT/artst_full/final_best` | 32.396 |

`MODEL_REGISTRY: dict[str, ModelSpec]` lives in `benchmark_runner.py` (single place).
Canonical decoding-mode strings: `"greedy"`, `"beam_5"`, `"beam_10"` (inputs `"beam"`/`"beam_<k>"` are normalized by `parse_decoding_mode`, §2.2). Test keys: `test_1_cv18`, `test_2_fleurs`, `test_3_mgb3`, `test_4_casablanca`.

### 2.2 Uniform inference interface (both `infer_whisper.py` and `infer_artst.py`)

```python
class Transcriber(Protocol):
    model_name: str
    def transcribe_batch(self, arrays: Sequence[np.ndarray], sampling_rate: int = 16000,
                         decoding_mode: str = "greedy", num_beams: int = 5,
                         num_return_sequences: int = 1,
                         return_confidence: bool = False,
                         repetition_guard: bool | None = None) -> list[dict]: ...      # None → loader default
        # each dict: {"text","normalized_text","latency_sec","model","alternatives","confidence"?}
        # latency_sec = AMORTIZED per-clip wall time of (feature extraction + generate + decode)

def load_transcriber(checkpoint: str | Path, model_name: str, device: str = "cuda",
                     dtype: str = "bf16", cache_dir: str | None = None,
                     repetition_guard: bool = False) -> Transcriber: ...   # guard default OFF (benchmarks = raw model)

def set_default_transcriber(transcriber: Transcriber) -> None: ...
def transcribe_audio(audio_path_or_array, sampling_rate: int = 16000,
                     decoding_mode: str = "greedy", num_beams: int = 5) -> dict: ...
    # exact 4-arg signature from REPO_STRUCTURE §4 (NO extra parameters); uses the default transcriber;
    # thread-safe (Lock); `alternatives` = top-3 beams when decoding_mode is beam else [].
```
**Frozen helpers — new additive file `src/common/inference_utils.py` (owner: Yousef; imported by both `infer_*.py`, `benchmark_runner`, `gradio_demo`):**
```python
@dataclass(frozen=True)
class DecodingSpec: name: str; num_beams: int          # name is the canonical record string

def parse_decoding_mode(decoding_mode: str, num_beams: int = 5) -> DecodingSpec:
    """"greedy" → ("greedy",1);  "beam" → (f"beam_{num_beams}", num_beams);  "beam_<k>" → ("beam_<k>", k)
    (k ≥ 2; the k in the string WINS over the num_beams argument). "beam_1"/unknown strings → ValueError.
    The returned `name` is what goes into `decoding_mode` of prediction records and result filenames."""
def cast_model_inputs(batch: Mapping[str, Tensor], device, dtype) -> dict[str, Tensor]:
    """Floating tensors (`input_features` / `input_values`) → `dtype` (= model.dtype) on `device`;
    `attention_mask` and any integer tensor stay torch.long. Used by every generate() call and by tests."""
def get_normalizer(data_config_path: str = "configs/data_config.yaml") -> Callable[[str], str]:
    """ArabicTextNormalizer(ArabicNormalizerConfig.from_dict(cfg["text_normalization"])).normalize — the ONE
    normalizer bound to the locked yaml; used by metrics, infer_* (`normalized_text`), error_analysis, collators' compute_metrics."""
```
Rules: input audio always passes through `src.common.audio_utils.load_and_resample` (16 kHz mono float32); `normalized_text = get_normalizer()(text)`; decoding strings are resolved **only** via `parse_decoding_mode` (benchmark CLI `--modes greedy,beam_5,beam_10`, demo `"beam"`+slider, `transcribe_audio("beam", 5)` all agree); batch-1 latency is measured with `torch.cuda.synchronize()` before/after. Tests `tests/test_inference_utils.py` (no GPU): all three mode forms, `beam_10` vs conflicting `num_beams`, invalid strings, dtype cast keeps `attention_mask` long.

### 2.3 Per-sample prediction record
Exactly `make_prediction_record(...)` output (see `src/common/io_utils.py`). **No schema change.** Speaker IDs are *not* in the record; `error_analysis` joins on `sample_id` with `results/manifests/cv18_test.csv` (`client_id`) when it needs speaker-level clustering.

### 2.4 Metric summary JSON (one file per model × test × decoding)
Path: `results/{whisper|artst}/{model_name}/{test_key}__{decoding_mode}.json`
```text
model_name, family, train_hours, test_key, decoding_mode, n_clips, audio_hours,
wer, cer (percent, 2-decimals), sub, del, ins, n_ref_words, n_ref_chars,
wer_ci95 [lo,hi], cer_ci95 [lo,hi], n_empty_pred, n_clips_truncated_30s,
mean_latency_sec_per_clip (amortized), rtf, batch_size, dtype, gpu, checkpoint,
git_commit, timestamp_utc, per_dialect {name: {n_clips, wer, cer}}   # Test 4 countries, etc.
```
Per-sample JSONL → `…/Arabic_ASR_Phase2/predictions/{model_name}/{test_key}__{decoding_mode}.jsonl` (git-ignored). Training summary → `results/{whisper|artst}/{run_name}/train_summary.json` (+ `log_history.csv`).

### 2.5 Metric conventions (locked)
- **WER** = (S+D+I)/N_ref_words, **corpus-level** (sum of errors ÷ sum of ref words), never the mean of per-utterance WERs. Reported in **percent**; may exceed 100.
- **CER** = same at character level on the *normalized* strings, **spaces counted as characters** (jiwer default).
- Empty normalized reference ⇒ utterance skipped and counted in `n_skipped_empty_ref`; empty hypothesis ⇒ all-deletion (valid).

---

## 3. Wave 1 — Shared Core (blocks everything; gate **G1** Fri 12:30, **G2** Fri 20:00)

Branch `shared/core`. Interfaces are frozen above, so Wave 2 builders start in parallel on Friday 09:30 without waiting.

### 3.1 `pyproject.toml` (owner: Yousef)
- `[build-system]` setuptools ≥ 68; `[project]` name `arabic-asr-phase2`, `requires-python = ">=3.10"`, version `0.1.0`.
- `dynamic = ["dependencies"]` with `[tool.setuptools.dynamic] dependencies = {file = ["requirements.txt"]}` (single dependency source; no duplication).
- `[tool.setuptools.packages.find] include = ["src*"]` so `import src.common…` works after `pip install -e .` in Colab and locally.
- `[project.optional-dependencies] dev = ["pytest>=8", "ruff"]`.
- `[tool.pytest.ini_options] testpaths=["tests"], pythonpath=["."], markers = ["slow","gpu"]`, `addopts="-q"`; `[tool.ruff] line-length=100`.
- Acceptance: `pip install -e .` then `pytest` passes on a fresh Colab runtime and on the local Windows machine.

### 3.2 `src/evaluation/`

#### `metrics.py` (owner: Yousef) — **critical path**
```python
@dataclass(frozen=True)
class ErrorCounts:
    substitutions: int; deletions: int; insertions: int; hits: int; ref_len: int
    errors: int                      # property: S + D + I
    rate: float                      # property: errors / ref_len * 100 (0.0 if ref_len == 0)

@dataclass
class ScoreResult:
    wer: float; cer: float           # percent
    words: ErrorCounts; chars: ErrorCounts
    n_utts: int; n_skipped_empty_ref: int

def edit_counts_words(ref: str, hyp: str) -> ErrorCounts:
    """Fast path: `hyp.strip() == ""` → ErrorCounts(S=0, D=len(ref.split()), I=0, hits=0) WITHOUT calling jiwer."""
    ...
def edit_counts_chars(ref: str, hyp: str) -> ErrorCounts: ...        # spaces counted; same empty-hyp fast path (D=len(ref))
def utterance_stats(refs: Sequence[str], hyps: Sequence[str]) -> pd.DataFrame:
    """One row/utt: w_sub,w_del,w_ins,w_hit,w_ref,c_sub,c_del,c_ins,c_hit,c_ref (empty refs dropped)."""
def compute_wer_cer(refs: Sequence[str], hyps: Sequence[str], *, normalize: bool = False) -> ScoreResult: ...
def score_records(records: Sequence[Mapping], *, verify_normalization: bool = True,
                  normalize_fn: Callable[[str], str] | None = None) -> ScoreResult:
    """Scores *_norm fields; if verify_normalization, asserts normalize_fn(prediction_raw)==prediction_norm
    and same for reference (guards against ad-hoc normalizers in either track). normalize_fn=None → get_normalizer()."""
def build_hf_compute_metrics(tokenizer, *, normalize_fn: Callable[[str], str] | None = None,
                             data_config_path: str = "configs/data_config.yaml",
                             label_pad_id: int = -100) -> Callable[[EvalPrediction], dict]:
    """Returns {"wer","cer"} in PERCENT for Seq2SeqTrainer.
    - normalize_fn=None → `get_normalizer(data_config_path)`, i.e. ArabicNormalizerConfig.from_dict(
      data_cfg["text_normalization"]) — NEVER the module-level default instance.
    - `pred_ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions`
      (Whisper/SpeechT5 may return (generated_ids, extra) tuples).
    - Replaces label_pad_id with tokenizer.pad_token_id in BOTH label_ids and pred_ids before
      batch_decode(skip_special_tokens=True); normalizes both sides."""
def bootstrap_ci(stats: pd.DataFrame, metric: Literal["wer","cer"] = "wer", n_boot: int = 1000,
                 seed: int = 42, cluster: Sequence | None = None, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap over utterances (or over `cluster` ids, e.g. client_id) using vectorized numpy on the
    per-utterance error/ref counts — no re-alignment inside the loop."""
def paired_bootstrap(stats_a: pd.DataFrame, stats_b: pd.DataFrame, n_boot: int = 1000, seed: int = 42,
                     cluster: Sequence | None = None) -> dict:
    """Same resampled indices for A and B → {"delta_wer": A−B, "ci_lo","ci_hi","p_a_better"}."""
```
Implementation notes (spec, not code): use `jiwer.process_words/process_characters` per utterance (never call jiwer with an empty reference list element); cross-check corpus WER against `jiwer.wer` in tests.

#### `tests/test_metrics.py` (owner: Yousef) — must exist **before** any training starts
Required test cases (exact expected values):
1. identical strings → WER = CER = 0.
2. `"ذهب الولد الى المدرسة"` vs one substituted word → S=1, WER = **25.0**.
3. one deleted word in 4-word ref → D=1, WER = **25.0**.
4. 2-word ref, 4-word hyp (2 extra) → I=2, WER = **100.0**.
5. 1-word ref, 3 unrelated words → S=1, I=2, WER = **300.0** (WER > 100 allowed).
6. empty hyp vs 4-word ref → D=4, WER = **100.0**.
7. empty reference is skipped, counted in `n_skipped_empty_ref`, no exception.
8. **Corpus vs mean-of-utterances:** refs `["a b", "c d e f g h i j"]`, hyps `["a b", ""]` → corpus WER = **80.0** (not 50.0).
9. CER counts spaces: `"ab cd"` vs `"ab ce"` → 1/5 = **20.0**.
10. Property test (seeded RNG, 200 random token strings): `S+D+I == errors`, `hits+S+D == ref_len`, corpus WER equals `jiwer.wer` to 1e-9.
11. `normalize=True`: `"أحمد ذهب"` vs `"احمد ذهب"` → 0.
12. `build_hf_compute_metrics` with a stub tokenizer: assert **no `-100` ever reaches `batch_decode`**; returns keys `wer`,`cer` in percent.
13. `bootstrap_ci`: deterministic for fixed seed; point estimate inside CI; `paired_bootstrap` on identical systems → `delta_wer == 0`, CI brackets 0.
14. `score_records` raises when `prediction_norm != normalize_fn(prediction_raw)` (bound normalizer from `get_normalizer`).
15. Test file runs with **no GPU/network** (< 5 s).
16. **Empty-hyp fast path:** `edit_counts_words("a b c", "")` → D=3, S=I=0; `edit_counts_chars("ab cd", "")` → D=5; whitespace-only hyp treated as empty; jiwer is not invoked (monkeypatch it to raise).
17. **Tuple predictions:** `build_hf_compute_metrics` given `EvalPrediction(predictions=(ids, extra), label_ids=…)` scores `ids` and does not raise.
18. **Normalizer binding:** `build_hf_compute_metrics(...)` with a yaml where `normalize_teh_marbuta: true` changes the score accordingly → proves `data_cfg["text_normalization"]` is bound, not the default instance.

#### `error_analysis.py` (owner: Adham)
```python
def load_predictions(path: str | Path) -> pd.DataFrame: ...                    # JSONL → DataFrame (+validates schema keys)
def breakdown_by(df: pd.DataFrame, group_col: str, *, min_group_size: int = 30,
                 n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """cols: group, n_clips, hours, n_ref_words, wer, cer, wer_ci_lo, wer_ci_hi, sub, del, ins, small_group_flag."""
def dialect_breakdown(df: pd.DataFrame) -> pd.DataFrame: ...                  # by `dialect` (Test 4 countries, T2, T3)
def fairness_breakdown_t1(df: pd.DataFrame, test_manifest_csv: str | Path
                          ) -> dict[str, pd.DataFrame]:
    """{"gender": …, "age": …}; joins client_id; adds n_speakers per group; speaker-clustered bootstrap CIs;
    groups below min_group_size are kept but flagged (never silently dropped). Group labels are the ACTUAL manifest
    values — gender: `male_masculine`, `female_feminine`, `unknown`; age: `teens, twenties, thirties, fourties
    (sic), fifties, sixties, nineties, unknown` — no re-mapping to male/female."""
def seen_unseen_breakdown(df: pd.DataFrame, train_manifest_csv: str | Path,
                          eval_manifest_csv: str | Path = "results/manifests/cv18_test.csv",
                          n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Test-1 only. Partitions clips by whether the normalized prompt (`reference_norm`) appears in the **Full train
    manifest** (same partition for every model → comparable; ~15.50 % overlap verified on disk). Rows: seen / unseen /
    all with n_clips, n_ref_words, wer, cer, CI. The report states the *unseen-prompt* WER next to the headline."""
def length_bucket_breakdown(df, edges_sec=(1, 3, 5, 8, 15, 30)) -> pd.DataFrame: ...
def hallucination_report(df, len_ratio: float = 3.0, ngram: int = 3, min_repeats: int = 3) -> dict:
    """Rates of: hyp_words > len_ratio × ref_words; repeated n-gram loops; per-clip WER > 100; empty predictions."""
def substitution_confusions(df, top_k: int = 25) -> dict[str, pd.DataFrame]: ...   # word- and char-level (ة/ه, ا/ى, ظ/ض …)
def best_worst_samples(df, k: int = 20, min_ref_words: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]: ...
def sentence_overlap_report(train_manifest_csv, eval_manifest_csv) -> dict:
    """{n_eval_sentences, n_overlapping(normalized-exact), pct_overlap}. Run at G0 on train↔val and train↔test
    (expect ≈ 15.50 % on Test 1)."""
def write_error_report(pred_jsonl: str | Path, out_dir: str | Path,
                       test_manifest_csv: str | Path | None = None) -> dict[str, Path]: ...
```

#### `benchmark_runner.py` (owner: Abanoub)
```python
@dataclass(frozen=True)
class ModelSpec: model_name: str; family: Literal["whisper","artst"]; checkpoint: str; train_hours: float; label: str
MODEL_REGISTRY: dict[str, ModelSpec]                       # §2.1, single source of truth

def run_benchmark(model_name: str, test_keys: Sequence[str], decoding_modes: Sequence[str],
                  *, checkpoint_override: str | None = None, batch_size: int = 32, dtype: str = "bf16",
                  max_samples: int | None = None, max_eval_sec: float = 30.0, resume: bool = True,
                  results_root: str = "results", predictions_root: str | None = None,
                  data_config_path: str = "configs/data_config.yaml") -> list[dict]:
    """Loads the Transcriber ONCE, loops tests×modes; skips (model,test,mode) whose summary JSON exists when
    resume=True; truncates audio to max_eval_sec and counts truncations; writes JSONL + summary JSON (§2.4);
    computes bootstrap CIs and per-dialect stats; logs GPU name, git commit."""

def run_latency_benchmark(model_name: str, *, test_key: str = "test_1_cv18", n_clips: int = 100,
                          warmup: int = 5, decoding_modes=("greedy","beam_5"), results_root="results") -> dict:
    """Batch-size-1, GPU-warm, synchronize()-timed end-to-end latency + RTF → results/comparison/latency_{model}.json
    (the ONLY latency numbers allowed in slides; batched amortized latency is not a latency claim)."""

def check_matrix(results_root: str = "results", required: dict | None = None) -> pd.DataFrame:
    """Completeness report of required (model × test × mode) cells; exit code ≠ 0 if any Tier-1 cell is missing."""

def aggregate_results(results_root: str = "results", out_csv: str = "results/comparison/all_metrics.csv") -> pd.DataFrame:
    """Long-format table: model_name,family,train_hours,test_key,decoding_mode,wer,cer,sub,del,ins,
    wer_ci_lo,wer_ci_hi,n_clips,audio_hours,mean_latency,rtf."""

def main(argv: Sequence[str] | None = None) -> None:
    # CLI: python -m src.evaluation.benchmark_runner --model whisper_small_full --tests all --modes greedy,beam_5
    #      [--max-samples 50] [--check-matrix] [--aggregate] [--latency]
```
Required matrix tiers (enforced by `check_matrix`):
- **Tier 1 (mandatory):** all 9 models × `test_1,2,3` × `greedy`.
- **Tier 2:** all 9 models × `test_4_casablanca` × `greedy`.
- **Tier 3:** `beam_5` for {`whisper_small_0h`, `whisper_small_full`, `artst_zeroshot`, `artst_full`} × T1–T3; `beam_10` for `artst_full` × T1 (paper setting).

#### `plot_results.py` (owner: Begad)
All figures: `matplotlib` `Agg`, 200 dpi, English labels only (avoid Arabic RTL font issues), colours fixed (Whisper = blue family, ArTST = orange family), CIs as error bars.
```python
def plot_nshot_curve(df, test_key="test_1_cv18", decoding_mode="greedy", metric="wer", out_path=...,
                     show_ci=True, show_artst=True) -> Path:
    """Whisper WER vs train hours on symlog x-axis (0h included, linthresh=1; points 0,1,2,4,8,16,32.4);
    ArTST 0-shot/Full as markers joined by a dashed line; annotate N=23 speakers."""
def plot_model_comparison_bars(df, test_keys, models, decoding_mode="greedy", metric="wer", out_path=...) -> Path: ...
def plot_dialect_gap(df, models, out_path) -> Path:        # grouped bars/heatmap T1, T2, T3, + 8 Casablanca countries
def plot_fairness(fair: dict[str, pd.DataFrame], out_path) -> Path: ...   # gender/age with CI + n annotations; x-tick labels are the actual
                                                                           # manifest labels (male_masculine / female_feminine / unknown, teens…)
def plot_decoding_ablation(df, models, out_path) -> Path: ...             # greedy vs beam_5 (vs beam_10)
def plot_error_composition(df, models, test_key, out_path) -> Path: ...   # stacked S/D/I
def plot_latency(latency_dfs, df, out_path) -> Path:                      # latency bars + WER-vs-latency scatter
def plot_training_curves(log_history_csvs: dict[str, Path], out_path) -> Path:  # val WER vs step per run, best step marked
def make_all_figures(all_metrics_csv="results/comparison/all_metrics.csv",
                     out_dir="results/figures") -> dict[str, Path]: ...
```

#### Additive shared helpers (new files, no edits to locked ones): `src/common/train_data.py` + `src/common/inference_utils.py` (owner: Yousef) + `tests/test_train_data.py`, `tests/test_inference_utils.py`
(`inference_utils.py` is specified in §2.2.)
```python
def build_val_mini_manifest(val_csv="results/manifests/cv18_val.csv",
                            out_csv="results/manifests/cv18_val_mini.csv",
                            n_clips: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Deterministic df.sample(n, random_state=seed) sorted by hf_index; asserts ⊂ cv18_val; commit the CSV."""
def load_train_dataset(manifest_csv, data_config_path="configs/data_config.yaml", cache_dir=None) -> Dataset:
    """Wraps load_cv18_from_manifest, then **adds an integer column** `input_length =
    (ds["duration_sec"] as np.array * 16000).astype(int)` (plain `add_column`, executed BEFORE the caller attaches
    `.with_transform()`); used by ArTST `group_by_length` and logged for Whisper. Train datasets only."""
def load_val_dataset(subset: Literal["mini","full"] = "mini", data_config_path=..., cache_dir=None) -> Dataset: ...
class WorkerSeededAugmentor:
    """Callable(np.ndarray)->np.ndarray. Built ONCE per DataLoader worker (lazy, on the worker's first call):
    seed = base_seed + 1000 * worker_id  (worker_id from torch.utils.data.get_worker_info(); 0 when num_workers=0).
    Never re-seeded per epoch/per call — with persistent_workers=True the RNG stream simply continues, so every
    epoch sees different perturbations. Prevents the identical-RNG-in-every-worker bug (forked workers copy
    AudioAugmentor.rng state). Eval/val datasets must NEVER receive one."""
```
Tests: val_mini ⊂ val; deterministic; 0 speaker overlap with train; `input_length` is `int64` and equals `int(duration_sec*16000)`; `WorkerSeededAugmentor` yields different streams for worker 0 vs 1, identical stream on re-instantiation with same worker id, and is constructed exactly once per worker; augmentor not attached to val/test pipelines.

**Wave 1 Definition of Done:** `pytest` green; `ruff` clean; no module imports from `whisper_track`/`artst_track`; synthetic-JSONL dry run of `write_error_report` + `make_all_figures` succeeds; `benchmark_runner --model whisper_small_0h --tests test_1_cv18 --max-samples 50` runs end-to-end (needs only Whisper stock weights).

---

## 4. Wave 2A — Track A: N-Shot Whisper (Abanoub & Yousef)

Branch `track-a/whisper-nshot`. Files: `src/whisper_track/{model_whisper,train_whisper,infer_whisper}.py`, `notebooks/01_track_a_whisper_nshot.ipynb`.

### 4.1 `model_whisper.py`
```python
def load_whisper_config(path: str = "configs/whisper_config.yaml", run_name: str | None = None,
                        hardware: str | None = None) -> dict:
    """Merges: defaults ← hardware_profile (auto-detected from torch.cuda.get_device_name: 'A100'→a100, 'L4'→l4,
    else l4) ← run overrides. Asserts per_device_bs × accum == 32."""
def load_processor(pretrained_id: str = "openai/whisper-small", cache_dir: str | None = None) -> WhisperProcessor:
    """Calls tokenizer.set_prefix_tokens(language="arabic", task="transcribe", predict_timestamps=False)."""
def load_model(pretrained_id: str, *, freeze_conv_stem: bool = True, dropout: float = 0.1,
               spec_augment: Mapping[str, Any], gradient_checkpointing: bool, cache_dir=None,
               finetuned: bool = True) -> WhisperForConditionalGeneration:
    """Sets config.dropout, apply_spec_augment=True & mask_* (see §7.1); freezes encoder.conv1, encoder.conv2,
    encoder.embed_positions only. UNCONDITIONALLY (regardless of gradient_checkpointing):
      model.config.use_cache = False                      # training mode; avoids KV-cache/ckpt conflict
      model.generation_config.language = "arabic"
      model.generation_config.task = "transcribe"
      model.generation_config.forced_decoder_ids = None   # prefix comes from labels / language+task, not forced ids
      model.generation_config.use_cache = True            # eval-time generate() keeps the KV cache
    suppress_tokens: if finetuned=True → generation_config.suppress_tokens = []; if finetuned=False (zero-shot
    `whisper_small_0h`) → keep the STOCK suppress_tokens. `begin_suppress_tokens` is NEVER cleared in any case."""
def configure_generation(model, *, decoding_mode: str, num_beams: int, max_new_tokens: int = 225,
                         finetuned: bool = True) -> None:
    """Resolves the mode via parse_decoding_mode; re-asserts language/task/forced_decoder_ids=None/use_cache=True,
    sets num_beams + max_new_tokens; applies the same suppress_tokens rule as load_model (stock for zero-shot)."""

@dataclass
class WhisperDataCollator:
    processor: WhisperProcessor
    decoder_start_token_id: int
    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]: ...

def make_whisper_transform(processor: WhisperProcessor,
                           augmentor: Callable[[np.ndarray], np.ndarray] | None,
                           max_label_tokens: int = 200) -> Callable[[dict[str, list]], dict[str, list]]:
    """`datasets.with_transform` fn — receives a **batched `dict[str, list]`** (even for single-row access) and returns
    a `dict[str, list]`:
      0. PASSTHROUGH GUARD: `if "audio" not in batch: return batch` (Trainer/samplers read other columns such as
         `input_length` through the same transform; they must come back untouched).
      1. for each i: arr = batch["audio"][i]["array"] → (augmentor(arr) if train) →
         feature_extractor(arr, sampling_rate=16000).input_features[0]  (80×3000)
      2. labels[i] = tokenizer(batch["reference_norm"][i]).input_ids; assert len ≤ max_label_tokens (CV ≤ 15 s ≪ 448).
      3. return {"input_features": [...], "labels": [...]} (lists, one entry per row)."""
```
**Collator / label-masking (exact steps):**
1. Pad `input_features` with `processor.feature_extractor.pad(..., return_tensors="pt")` (already 80×3000 → trivial stack).
2. Pad `labels` with `processor.tokenizer.pad(..., return_tensors="pt")` → `input_ids`, `attention_mask`.
3. **`labels = input_ids.masked_fill(attention_mask.ne(1), -100)`** — padding positions get `-100` so cross-entropy ignores them.
4. If **every** sequence starts with `decoder_start_token_id` (`<|startoftranscript|>`, 50258), strip column 0 (the model re-prepends it via `shift_tokens_right`). Resulting target = `<|ar|><|transcribe|><|notimestamps|> … <|endoftext|>`.
5. Do **not** pass `decoder_input_ids` (the model builds them from `labels`).
6. Unit tests (`tests/test_whisper_collator.py`): (a) CPU/no-network with a stub tokenizer: ragged batch → `(labels == -100).sum()` equals total padding; first column ≠ SOT; last non-pad token = `<|endoftext|>`; (b) transform passthrough: batch without `"audio"` is returned unchanged, batched dict input returns equal-length lists; (c) `@pytest.mark.slow` **gradient-flow test** (real `whisper-small`, `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`, 2 synthetic clips, `loss.backward()`): **`model.model.encoder.layers[0].self_attn.q_proj.weight.grad` is not None and `.abs().sum() > 0`**, frozen `encoder.conv1.weight.grad is None`, decoder layer-0 grad non-zero. The same assertion is logged as `grad_norm_encoder_layer0 > 0` after step 1 of the G3 smoke run (a zero/None grad = checkpointing silently detaching the encoder).

### 4.2 `train_whisper.py`
```python
def build_training_args(cfg: dict, run_name: str, output_dir: str, smoke: bool = False) -> Seq2SeqTrainingArguments: ...
def make_trainer(cfg: dict, run_name: str, drive_root: str, smoke: bool = False) -> Seq2SeqTrainer:
    """Datasets: train (WorkerSeededAugmentor if cfg.augmentation) ; eval=val_mini (no aug) ; callbacks:
    EarlyStoppingCallback(patience=3, threshold=0.1), TrainSummaryCallback (writes log_history.csv);
    `processing_class=processor.feature_extractor` (so preprocessor_config is saved with every checkpoint);
    compute_metrics=build_hf_compute_metrics(processor.tokenizer, data_config_path=…). NO group_by_length for Whisper."""
def train_one_run(run_name: str, *, config_path: str = "configs/whisper_config.yaml",
                  data_config_path: str = "configs/data_config.yaml",
                  drive_root: str = "/content/drive/MyDrive/Arabic_ASR_Phase2",
                  resume: bool = True, smoke: bool = False, max_steps: int | None = None) -> dict:
    """0) FRESH START PER RUN: `set_global_seed(cfg.seed)` first, then load the model from the *base* id
          (`openai/whisper-small`) — never from a previous run's weights (N-shot runs are independent, DATA_CONTRACT §5).
       1) resume = get_last_checkpoint(output_dir) (None if absent — never pass resume_from_checkpoint=True blindly,
          it raises when no checkpoint exists);
       2) trainer.train(resume_from_checkpoint=resume);
       3) save best weights → <run>/final_best (model + processor [feature_extractor+tokenizer] + generation_config)
          and COPY trainer_state.json into final_best/;
       4) evaluate best on FULL cv18_val and on a 300-clip train probe (no aug) → train_summary.json
          {run_name, n_train_clips, epochs_planned, best_step, best_val_mini_wer, val_full_wer/cer, train_probe_wer,
           early_stopped, wall_clock_min, samples_per_sec, grad_norm_encoder_layer0_step1, gpu,
           versions{torch,transformers,datasets,jiwer}, seed, cfg};
       5) checkpoint-* are KEPT (save_total_limit=2, 2 TB Drive); `cleanup_checkpoints` runs only with --cleanup (D9)."""
def cleanup_checkpoints(output_dir: str, keep: Sequence[str] = ("final_best",)) -> None: ...   # opt-in only
def main(argv=None) -> None:
    # python -m src.whisper_track.train_whisper --runs whisper_1h,whisper_full [--smoke] [--no-resume] [--max-steps N] [--cleanup]
```
**`Seq2SeqTrainingArguments` essentials:** `predict_with_generate=True`, `generation_max_length=225`, `generation_num_beams=1`, `eval_strategy=save_strategy="steps"`, `load_best_model_at_end=True`, `metric_for_best_model="wer"`, `greater_is_better=False`, `save_total_limit=2`, `remove_unused_columns=False`, `label_names=["labels"]`, `bf16=True`, `gradient_checkpointing=<hardware profile>`, **`gradient_checkpointing_kwargs={"use_reentrant": False}`** (always passed; the reentrant variant needs inputs with `requires_grad`, which the frozen conv stem does not provide → encoder layers silently get no gradient / PyTorch warning), `optim="adamw_torch_fused"`, `max_grad_norm=1.0`, `group_by_length=False`, `report_to=["tensorboard"]` (logs on Drive), `dataloader_num_workers=4`, `dataloader_persistent_workers=True`, `dataloader_prefetch_factor=4`, `seed=data_seed=42`.

### 4.3 `infer_whisper.py`
- Implements `load_transcriber`, `WhisperTranscriber.transcribe_batch`, `set_default_transcriber`, `transcribe_audio` (§2.2).
- `greedy` → `num_beams=1`; `beam` → `num_beams=5` (config `decoding.beam`); `max_new_tokens=225`. Modes are resolved only through `parse_decoding_mode` (§2.2). Zero-shot `whisper_small_0h` is loaded with `finetuned=False` (stock `suppress_tokens`); fine-tuned checkpoints with `finetuned=True`. The loader sets `model.config.use_cache=True` and `generation_config.use_cache=True` for inference.
- Features computed with `processor.feature_extractor(arrays, sampling_rate=16000, return_tensors="pt")`, then `cast_model_inputs(batch, device, model.dtype)` (bf16 features; no attention_mask for Whisper); audio truncated to 30 s by the caller (`benchmark_runner`) and defensively inside the transcriber.
- Optional `return_confidence`: mean token probability via `output_scores=True` + `compute_transition_scores` (P2 — drop first if short on time).
- **Hallucination guard:** `repetition_guard: bool` is a parameter of `load_transcriber` (default **False**) and `transcribe_batch` (`None` → loader default); `transcribe_audio()` keeps its frozen 4-arg signature and therefore inherits the loader's setting. Guard = truncate at the 3rd consecutive repeat of an n-gram and record `guard_triggered`; `no_repeat_ngram_size=0`. **Off** for all benchmarks (reported WER = raw model), **on** in the demo (`load_transcriber(..., repetition_guard=True)`).

### 4.4 `notebooks/01_track_a_whisper_nshot.ipynb` (thin launcher — no logic)
Cells: (1) mount Drive, set `HF_HOME=/content/hf_cache`, read `HF_TOKEN` from Secrets · (2) `git clone/pull`, `pip install -e .`, print GPU + CU balance · (3) `pytest tests -q` · (4) `RUNS = [...]` parameter cell (A1/A2 split of §7.3) · (5) `!python -m src.whisper_track.train_whisper --runs $RUNS` · (6) print `train_summary.json` tables · (7) `!python -m src.evaluation.benchmark_runner --model <each> --tests all --modes greedy` · (8) `git add results/whisper && git commit && git push` (small JSON/CSV only).

---

## 5. Wave 2B — Track B: ArTST (Begad & Adham)

Branch `track-b/artst`. Files: `src/artst_track/{model_artst,train_artst,infer_artst}.py`, `notebooks/02_track_b_artst_finetune.ipynb`.

### 5.1 `model_artst.py`
```python
def load_artst_config(path="configs/artst_config.yaml", run_name: str | None = None, hardware: str | None = None) -> dict: ...
def load_tokenizer_and_processor(pretrained_id: str = "MBZUAI/artst_asr", cache_dir=None
                                 ) -> tuple[SpeechT5Tokenizer, SpeechT5Processor]:
    """MUST follow the model-card pattern: tokenizer = SpeechT5Tokenizer.from_pretrained(id);
    processor = SpeechT5Processor.from_pretrained(id, tokenizer=tokenizer)."""
def load_model(pretrained_id: str, *, freeze_feature_encoder: bool = True, cache_dir=None, dtype=None
               ) -> SpeechT5ForSpeechToText:
    """Calls model.freeze_feature_encoder() when requested; leaves SpeechT5 default dropout / layerdrop /
    config.apply_spec_augment (mask_time_prob=0.05, mask_time_length=10) ON — log their values.
    UNCONDITIONALLY sets `model.config.use_cache = False` for training (inference loader re-enables it)."""
def tokenizer_coverage_report(tokenizer, texts: Sequence[str]) -> dict:
    """{unk_char_rate, top_unk_chars, roundtrip_exact_rate}. GATE: unk rate < 0.5 %, round-trip ≥ 99.5 %."""

@dataclass
class SpeechT5ASRCollator:
    processor: SpeechT5Processor
    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]: ...

def make_artst_transform(processor: SpeechT5Processor,
                         augmentor: Callable[[np.ndarray], np.ndarray] | None
                         ) -> Callable[[dict[str, list]], dict[str, list]]:
    """`datasets.with_transform` fn — receives a **batched `dict[str, list]`** and returns a `dict[str, list]`:
      0. PASSTHROUGH GUARD: `if "audio" not in batch: return batch`  (required: `group_by_length` /
         LengthGroupedSampler reads `dataset["input_length"]` through this same transform).
      1. for each i: arr = batch["audio"][i]["array"] → (augmentor(arr) if train) →
         processor(audio=arr, sampling_rate=16000).input_values[0]
      2. labels[i] = processor(text_target=batch["reference_norm"][i]).input_ids   # ends with </s>, no BOS
      3. return {"input_values": [...], "labels": [...]} (one entry per row)."""
```
**Collator / label-masking (exact steps):**
1. Pad `input_values` with `processor.feature_extractor.pad(..., return_tensors="pt", padding=True, return_attention_mask=True)` — **`padding=True` and `return_attention_mask=True` are mandatory** (identical settings in `infer_artst.py`); `attention_mask` is kept as `torch.long`.
2. Pad `labels` with `processor.tokenizer.pad(..., return_tensors="pt")`.
3. **`labels = input_ids.masked_fill(attention_mask.ne(1), -100)`.**
4. Do **not** strip a leading token (tokenizer adds only a trailing `</s>`); do **not** build `decoder_input_ids` — `SpeechT5ForSpeechToText.forward` calls `shift_tokens_right(labels, pad_token_id, decoder_start_token_id)` which also converts `-100 → pad`.
5. Tests (`tests/test_artst_collator.py`, small, may download tokenizer only): ragged batch → `-100` count = padding count and `attention_mask` present with dtype `torch.long`; transform passthrough (batch without `"audio"` returned unchanged; batched dict in/out); `decode(encode(s)) == s` for 200 normalized train sentences; **padding invariance with the mask**: forward of one clip alone vs the same clip zero-padded in a batch *with* `attention_mask` → logits max-abs-diff < 1e-3 (if it fails, escalate to the Planner — do not drop the mask).
- Use `group_by_length=True` with **`length_column_name="input_length"`** (integer column added by `train_data.load_train_dataset`, §3.2) to minimize padding — ArTST cost scales with real clip length (unlike Whisper's fixed 30 s).

### 5.2 `train_artst.py`
```python
def build_training_args(cfg: dict, run_name: str, output_dir: str, smoke: bool = False) -> Seq2SeqTrainingArguments: ...
def make_trainer(cfg: dict, run_name: str, drive_root: str, smoke: bool = False) -> Seq2SeqTrainer: ...
def train_one_run(run_name: str, *, config_path="configs/artst_config.yaml", data_config_path="configs/data_config.yaml",
                  drive_root="/content/drive/MyDrive/Arabic_ASR_Phase2", resume=True, smoke=False,
                  max_steps=None) -> dict: ...                    # same step-0→5 contract & train_summary.json as Track A (fresh base `MBZUAI/artst_asr` + set_global_seed per run; keep checkpoints; cleanup opt-in)
    # step 3 for ArTST — `final_best/` MUST contain: model weights + config + generation_config, the processor
    #   (preprocessor_config.json), the tokenizer **including `spm_char.model`** (+ tokenizer_config / special_tokens_map),
    #   and a copy of trainer_state.json. Verified by reloading (G3).
def cleanup_checkpoints(output_dir, keep=("final_best",)) -> None: ...      # opt-in (--cleanup)
def make_trainer(...) -> Seq2SeqTrainer:
    # passes `processing_class=processor` (Transformers ≥ 4.46 — see §9 requirements delta); group_by_length=True,
    # length_column_name="input_length"; compute_metrics=build_hf_compute_metrics(processor.tokenizer, data_config_path=…)
def main(argv=None) -> None:
    # python -m src.artst_track.train_artst --runs artst_full [--smoke] [--no-resume]
```
Same `Seq2SeqTrainingArguments` essentials as Track A (`predict_with_generate=True`, `generation_max_length=200` — *validation only*, clips ≤ 15 s —, greedy val decode, `metric_for_best_model="wer"`, EarlyStopping patience 3 / threshold 0.1, `remove_unused_columns=False`, `group_by_length=True`, `length_column_name="input_length"`; `gradient_checkpointing` off). **bf16 fallback:** if loss is NaN/inf in the first 100 steps or val WER at step 300 is worse than ArTST-0 by > 5 abs-pts with a diverging loss → rerun with `bf16=False, tf32=True` (A100/L4 TF32), documented in `train_summary.json`.

### 5.3 `infer_artst.py`
- Same interface as §2.2. `generate(**inputs, max_length=450, num_beams=k)` where `k` comes from `parse_decoding_mode` (`greedy`→1, `beam`→5, `beam_10` paper setting — model card uses 10 — via `--modes beam_10`). **`max_length=450` for all three decoding configs** (= SpeechT5 `config.max_text_positions`; the transcriber asserts `max_length ≤ model.config.max_text_positions`). Rationale: ArTST is character-level, so 15–30 s Test 2–4 clips can need > 200 characters and the old 200 cap truncated them (counted as deletions). Validation during training keeps 200 (≤ 15 s clips).
- Inputs are built with `processor(audio=array, sampling_rate=16000, padding=True, return_attention_mask=True, return_tensors="pt")` (**mandatory**, same as the training collator) and passed through `cast_model_inputs` (`input_values` → `model.dtype`, `attention_mask` stays `torch.long`).
- `processor.batch_decode(ids, skip_special_tokens=True)`; `use_cache=True` re-enabled on the loaded model for inference.
- `alternatives` via `num_return_sequences=min(3, num_beams)` for single-clip/demo calls only.
- `repetition_guard` is accepted for interface symmetry and is a no-op unless explicitly implemented (default False).
- KenLM shallow fusion: **out of scope** (no Arabic LM available offline; Phase 1 says it is a separate model) → mention as future work.

### 5.4 `notebooks/02_track_b_artst_finetune.ipynb` (thin launcher)
Same skeleton as notebook 01, plus: (3b) run `tokenizer_coverage_report` and the padding-invariance test, (4) `!python -m src.evaluation.benchmark_runner --model artst_zeroshot --tests test_1_cv18 --modes greedy` **before** training (this is the Friday 15:00 baseline and a pipeline sanity check), (5) train `artst_full`, (7) benchmark matrix for `artst_zeroshot` & `artst_full` incl. `beam_5` and `beam_10`.

---

## 6. Wave 3 — Demo & Aggregation (Sat)

### 6.1 `notebooks/03_evaluate_and_plot_all.ipynb` (owners: Abanoub + Begad)
Thin launcher: mount Drive → clone → `pip install -e .` → `benchmark_runner --check-matrix` (must pass Tier 1) → `--aggregate` → `error_analysis.write_error_report` for {`whisper_small_0h`, `whisper_small_full`, `artst_zeroshot`, `artst_full`} on every test → `fairness_breakdown_t1` + **`seen_unseen_breakdown`** (Test 1) → `paired_bootstrap` (Whisper-Full vs ArTST-Full on T1, T2, T3) → `make_all_figures` → export `results/comparison/{all_metrics.csv, headline_table.md, paired_tests.json, fairness_t1.csv, hallucination.csv, sentence_overlap.json}` → commit small outputs only.

### 6.2 `app/gradio_demo.py` (owners: Yousef + Adham; branch `feat/gradio-demo`)
```python
@dataclass
class DemoConfig:
    whisper_variants: dict[str, str]        # {"0h (zero-shot)": hf id, "4h": path, "Full": path, ...}
    artst_variants: dict[str, str]
    default_whisper: str = "Full"; default_artst: str = "Full"
    device: str = "cuda"; dtype: str = "bf16"; max_audio_sec: float = 30.0; cache_size: int = 2

class ModelCache:                                           # LRU of loaded Transcribers (VRAM-safe on RTX 3070 8 GB)
    def get(self, family: str, variant: str) -> Transcriber: ...
def run_both(audio_path: str | None, decoding_mode: str, num_beams: int,
             whisper_variant: str, artst_variant: str) -> tuple[str, str, str, pd.DataFrame]:
    """Returns (whisper_text, artst_text, status_msg, latency_table[model, latency_s, RTF, decoding]).
    Handles None/empty audio, >30 s (warns + truncates), silence, and per-model exceptions (one model failing
    must not blank the other panel). Whisper side is loaded with `repetition_guard=True` (via `ModelCache` → `load_transcriber(..., repetition_guard=True)`); ArTST unchanged. Decoding strings pass through `parse_decoding_mode`."""
def build_demo(cfg: DemoConfig, mock: bool = False) -> "gr.Blocks": ...
    # gr.Audio(sources=["microphone","upload"], type="filepath"); Radio(greedy|beam); Slider(num_beams 2–10);
    # Dropdowns for N-shot variant (Whisper) — lets the audience *hear* the N-shot story live;
    # two Textboxes (rtl) side-by-side; latency Dataframe; 3 bundled example clips (CV test, FLEURS, MGB-3).
def main(argv=None) -> None:
    # python -m app.gradio_demo --whisper-ckpt … --artst-ckpt … [--share] [--mock] [--device cuda|cpu]
```
`--mock` returns canned strings so the UI can be built/tested before checkpoints exist. A GPU `threading.Lock` serializes `generate`.

### 6.3 `notebooks/04_launch_gradio_demo.ipynb`
Mount Drive → clone → `pip install -e .` → `!python -m app.gradio_demo --share` → prints the public URL (microphone requires the HTTPS `share` link in Colab). **Backup plan:** (a) record a ≤ 5-min screen capture of the demo on Sunday; (b) copy `final_best` of `whisper_full` + `artst_full` (~1.0 GB + 0.6 GB) to the local RTX 3070 laptop and run `python -m app.gradio_demo --device cuda` offline.

---

## 7. Hyperparameters, Collator Regularization & Runtime Estimates

### 7.1 Anti-overfitting stack (the "23 vs 642 speakers" countermeasures)

| Layer | Whisper-small (Track A) | ArTST (Track B) |
| :-- | :-- | :-- |
| **Waveform augmentation (train only)** | `AudioAugmentor` via `WorkerSeededAugmentor`; `data_config.augmentation` as locked: apply_prob 0.5; speed {0.9,1.0,1.1} p 0.3; Gaussian noise SNR 15–30 dB p 0.3; gain ±6 dB p 0.3 (≈ 33 % of clips get ≥ 1 op) | identical |
| **SpecAugment (model-internal, train only)** | `apply_spec_augment=True, mask_time_prob=0.05, mask_time_length=10, mask_time_min_masks=2, mask_feature_prob=0.05, mask_feature_length=10` | HF SpeechT5 defaults (`apply_spec_augment=True, mask_time_prob=0.05, mask_time_length=10`) — keep ON |
| **Dropout** | `dropout=0.1` (stock = 0.0) | stock (0.1 hidden/positional/attention/activation, layerdrop 0.1) |
| **Frozen front-end** | `encoder.conv1/conv2/embed_positions` | CNN feature encoder (`freeze_feature_encoder()`) — see §9 delta |
| **Optimizer regularization** | AdamW, wd 0.01, clip 1.0, low LR 1e-5, 10 % warmup, linear decay | AdamW, wd 0.01, clip 1.0, LR 5e-5, 10 % warmup, linear decay |
| **Early stopping** | on `val_mini` WER (% points), patience 3 evals, threshold 0.1, `load_best_model_at_end` | same |
| **Budget scaling** | epochs ∝ 1/hours (12→5) so tiny subsets are not trained into memorization (locked in `whisper_config.yaml`) | 6 epochs max |
| **Diagnostics** | `train_probe_wer` (300 train clips, no aug) vs `val_full_wer` vs Test 1 → *generalization-gap table* for slides | same |
| **Ablation (stretch S2)** | `whisper_4h_noaug` vs `whisper_4h` on Test 1 → evidence that augmentation helps unseen speakers | — |

### 7.2 Exact hyper-parameters

**Common:** seed 42 · `bf16=True` · AdamW (`adamw_torch_fused`, β=(0.9,0.999)) · wd 0.01 · warmup_ratio 0.1 · linear decay · `max_grad_norm=1.0` · effective batch **32** · eval = `val_mini` (greedy) · EarlyStopping(patience 3, threshold 0.1 WER-pts) · `save_total_limit=2`, `load_best_model_at_end=True`, resume via `get_last_checkpoint` · 4 dataloader workers.

**Hardware profiles (D4):**

| Profile | per-device bs | grad-accum | grad-checkpointing | Whisper eval bs | ArTST eval bs |
| :-- | --: | --: | :-- | --: | --: |
| `a100` (40 GB) | 16 | 2 | off (Whisper) / off (ArTST) | 32 | 32 |
| `l4` (24 GB) | 16 | 2 | **on** (Whisper) / off (ArTST) | 16 | 32 |
OOM ladder: bs 16→8 with accum 4 (keeps effective 32).

**Track A — Whisper-small N-shot (LR 1e-5, locked per-run values from `whisper_config.yaml`):**

| Run | Clips | Epochs | Steps/epoch | Total steps (max) | Warmup steps | eval/save every | Evals (≤) |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| `whisper_0h_zeroshot` | — | eval only | — | — | — | — | — |
| `whisper_1h` | 839 | 12 | 27 | 324 | 32 | 50 | 6 |
| `whisper_2h` | 1,704 | 10 | 54 | 540 | 54 | 100 | 5 |
| `whisper_4h` | 3,456 | 8 | 108 | 864 | 86 | 150 | 5 |
| `whisper_8h` | 6,959 | 6 | 218 | 1,308 | 131 | 200 | 6 |
| `whisper_16h` | 13,980 | 5 | 437 | 2,185 | 219 | 300 | 7 |
| `whisper_full` | 28,407 | 5 | 888 | 4,440 | 444 | 400 | 11 |

Decoding: greedy (`num_beams=1`) and beam (`num_beams=5`), `max_new_tokens=225`.

**Track B — ArTST (LR 5e-5):** `artst_full`: 28,407 clips · 6 epochs · 888 steps/epoch → **5,328 steps max** · warmup 533 · eval/save every 300 (≤ 17 evals) · `generation_max_length=200` (validation only, clips ≤ 15 s) · test-time decoding greedy / `beam_5` / `beam_10`, all with `max_length=450`.
- **Decision rule (pre-registered):** if `artst_full` val_mini WER at step 300 is worse than ArTST-0's val_mini WER by > 2 abs-pts *or* loss spikes → restart with **LR 2e-5** (`artst_full_lr2e5`). To remove the dependency on this judgement call, Adham runs **`artst_full_lr2e5` in parallel as insurance** (≈ 1.2–2.7 h). The run with the lower **best val_mini WER** becomes the reported `artst_full`; the other is reported in the appendix (never selected on test).

### 7.3 Runtime estimates (planning-grade — **recalibrate on Friday from `samples_per_sec` of the smoke run**)

Assumed training throughput: Whisper-small **A100 ≈ 30 samples/s**, **L4 ≈ 12 samples/s** (30 s padded input dominates; short clips don't help). ArTST **A100 ≈ 60**, **L4 ≈ 25 samples/s** (raw-waveform, cost ∝ real duration). Eval of `val_mini` (1,000 clips, greedy): Whisper ≈ 40 s A100 / 100 s L4; ArTST ≈ 70 s / 150 s. Per-run overhead (model load + full-val + probe + save) ≈ 3–5 min. First run in a fresh session also pays CV-18 download ≈ 5–10 min (ephemeral `/content/hf_cache`).

| Run | Samples (clips × epochs) | A100 total | L4 total |
| :-- | --: | --: | --: |
| `whisper_1h` | 10,068 | ≈ 13 min | ≈ 27 min |
| `whisper_2h` | 17,040 | ≈ 16 min | ≈ 35 min |
| `whisper_4h` | 27,648 | ≈ 22 min | ≈ 50 min |
| `whisper_8h` | 41,754 | ≈ 30 min | ≈ 71 min |
| `whisper_16h` | 69,900 | ≈ 47 min | ≈ 1 h 52 min |
| `whisper_full` | 142,035 | ≈ 1 h 29 min | ≈ 3 h 38 min |
| **Whisper total (upper bound; early stopping usually shortens)** | 308,445 | **≈ 3 h 37 min** | **≈ 8 h 33 min** |
| `artst_full` | 170,442 | ≈ 1 h 12 min | ≈ 2 h 41 min |
| `artst_full_lr2e5` (insurance) | 170,442 | ≈ 1 h 12 min | ≈ 2 h 41 min |

**Session split (balanced ≈ 150 k samples each):**
- **A1 (Abanoub):** `whisper_full` → `whisper_1h` (152 k samples; A100 ≈ 1 h 42 min · L4 ≈ 4 h 05 min).
- **A2 (Yousef):** `whisper_16h` → `whisper_8h` → `whisper_4h` → `whisper_2h` (156 k; A100 ≈ 1 h 55 min · L4 ≈ 4 h 28 min). Order puts the long, risky runs first; short ones (4h/2h) are cheap to re-run.
- **B1 (Begad):** `artst_zeroshot` eval → `artst_full`. **B2 (Adham):** `artst_full_lr2e5`.

**Evaluation matrix cost** (audio ≈ 10–12 h per model-mode over T1–T4; Whisper greedy ≈ 150× real-time A100 / 60× L4; ArTST greedy ≈ 100× / 40×; beam_5 ≈ 3× slower; beam_10 ≈ 5×): Tier 1+2 ≈ **40 min A100 / 100 min L4**; Tier 3 ≈ **70 min A100 / 175 min L4**; split over 4 sessions ≈ 30–70 min wall-clock. Plus first-time download of FLEURS / MGB-3 / Casablanca per session (≈ 10–20 min) — put a *pre-warm* cell first in every eval notebook.

**Reality-check bands (planning priors, NOT targets or claims):** Whisper-small-0h on Test 1 plausibly 35–60 % WER; ArTST-0 (already MGB-2 fine-tuned) plausibly 20–50 %; Full fine-tunes materially lower on Test 1. Sanity triggers for the Reviewer: any val WER ≥ 100 % on Test 1 or val WER *not decreasing in the first 3 evals* ⇒ suspect label/normalization/collator bug, not a modelling result.

**Scope-cut ladder** (apply in order if measured throughput < 60 % of assumption or sessions are lost): ① drop Test 4 (bonus) ② drop `beam_10` and stretch runs ③ `whisper_full`/`artst_full` epochs 5→3 (document!) ④ run `whisper_16h` with 4 epochs. **Never cut:** 0h/1h/2h/4h/8h/16h/Full Whisper, ArTST-0/Full, Tier-1 matrix.

---

## 8. Strict Execution Schedule (Africa/Cairo)

Colour code: **[S]** shared · **[A]** Track A · **[B]** Track B. Every block ends at a gate; a missed gate by > 2 h triggers the scope-cut ladder (§7.3).

### Friday 18 Dec — "Build & launch"
| Time | Who | Task | Gate |
| :-- | :-- | :-- | :-- |
| 09:00–09:30 | All | Kick-off; create branches; verify A1–A4; `pytest` existing tests; Drive quota; HF token; Colab A100/L4 availability | **G0** |
| 09:30–12:30 | Yousef **[S]** | `pyproject.toml`, `metrics.py`, `tests/test_metrics.py`, `train_data.py` (+`cv18_val_mini.csv`) | **G1** 12:30 |
| 09:30–14:00 | Abanoub **[A]** | `model_whisper.py`, `train_whisper.py` (+collator test) | — |
| 09:30–14:00 | Begad **[B]** | `model_artst.py`, `train_artst.py` (+tokenizer/collator tests) | — |
| 09:30–15:00 | Adham **[B]** | `error_analysis.py` → `infer_artst.py` | — |
| 12:30–15:00 | Yousef **[A]** | `infer_whisper.py` | — |
| 13:00–18:00 | Abanoub **[S]** | `benchmark_runner.py` (after `train_whisper`) | **G2** 20:00 |
| 14:00–18:00 | Begad **[S]** | `plot_results.py` (after `train_artst`) | **G2** |
| 14:00–15:00 | A, B | **Smoke runs** (`--smoke`: 64 clips, 20 steps, eval on 64 val clips) on real GPUs; read `samples_per_sec` → update §7.3 | **G3** 15:00 |
| 15:00–15:40 | Abanoub / Begad | **Pilots:** `whisper_1h` full run; `artst_zeroshot` on Test 1 (via runner) — verify val WER falls, no `-100` bug, sane baselines | **G3** 16:00 |
| 16:00 → | A1, A2, B1, B2 | **Launch long runs** (§7.3 split); keep tabs open; monitor TensorBoard; auto-resume on disconnect | — |
| 16:00–20:00 | Adham/Yousef | Finish `infer_*` edge cases; start `app/gradio_demo.py --mock` UI skeleton | — |
| 20:00 | Reviewer | Wave 1 + Wave 2 code audit | **G2** |
| 22:00 | All | Training progress check; relaunch/resume failures | — |

### Saturday 19 Dec — "Finish training, benchmark everything, build demo"
| Time | Who | Task | Gate |
| :-- | :-- | :-- | :-- |
| 08:00 | All | All `final_best/` + `train_summary.json` present; failed runs re-launched with resume | **G4** |
| 08:30–14:00 | A1/A2/B1/B2 | `benchmark_runner` Tier 1 → Tier 2 → Tier 3 (4 parallel sessions; pre-warm datasets) + `--latency` | **G5** 14:00 |
| 08:30–14:00 | Abanoub (idle GPU) | *Stretch S2* `whisper_4h_noaug` (A100 only) | — |
| 10:00–18:00 | Yousef + Adham **[S]** | `gradio_demo.py` real-checkpoint integration, `04_launch_gradio_demo.ipynb`, demo tests (mic, upload, >30 s, silence) | **G6** 20:00 |
| 14:00–20:00 | Abanoub + Begad **[S]** | `03_evaluate_and_plot_all.ipynb`: aggregate, error analysis, fairness, paired bootstrap, figures v1 | **G7** 23:00 |
| 14:00–20:00 | B1/B2 | *Stretch S1* `artst_4h`, `artst_16h`; S3 `whisper_1h` seeds 43/44 (cheap) — **only if G5 passed** | — |
| 20:00–23:00 | All | Interpretation workshop: write the 6 headline findings (§8.1), draft `TECHNICAL_REPORT.md` skeleton | **G7** |

### Sunday 20 Dec — "Freeze, document, rehearse"
| Time | Who | Task | Gate |
| :-- | :-- | :-- | :-- |
| **09:00** | All | **EXPERIMENT FREEZE.** No new training/benchmarks; `git tag results-freeze` | — |
| 09:00–13:00 | All | Final figures; `README.md` results + Drive links; `TECHNICAL_REPORT.md`; `PRESENTATION_GUIDE.md` | — |
| 13:00 | Reviewer | **Final audit** incl. one *from-scratch* reproduction (re-run 200 Test-1 clips of one model; must match stored per-clip predictions exactly) | **G8** |
| 14:00–18:00 | All | Slides, ≤ 5-min demo video, Q&A bank (§8.2) | — |
| 18:00–21:00 | All | Rehearsal #1 (timed 10 min) and #2 with hostile Q&A | **G9** 21:00 |
| 21:00 | All | `git tag v1.0-defense`; copy `deliverables/` to Drive **and** two local laptops; test offline demo on RTX 3070 | — |

### Monday 21 Dec
Arrive early; run `04_launch_gradio_demo.ipynb` **60 min before** (Colab GPU can be reclaimed) and keep the offline laptop demo + video as fallbacks.

### 8.1 The six headline findings the analysis must be able to defend (each needs a figure/table)
1. **N-shot curve** on Test 1 (WER vs 0/1/2/4/8/16/Full) — shape, plateau, and the 23-speaker confound.
2. **Whisper-small vs ArTST** zero-shot and Full on Test 1 (paired-bootstrap Δ and CI), with D6 disclosure.
3. **Cross-domain drop** T1 → T2 (accented MSA) → T3 (Egyptian dialect) → T4 (8 countries); **forgetting/transfer** after MSA fine-tuning (Paper 1's Table 4 analogue: Full vs 0h on T2/T3).
4. **Decoding:** greedy vs beam_5 (vs ArTST beam_10) — WER gain vs latency cost.
5. **Fairness on Test 1:** gender/age WER with group sizes and CIs; explicit "insufficient evidence" wording for small groups (answers Phase 1's critique).
6. **Failure modes:** hallucination/repetition rate on dialects, S/D/I composition, top confusions; **latency/RTF** at batch-1.

### 8.2 Q&A prep seeds (put in `PRESENTATION_GUIDE.md`)
Why Whisper-small and not large-v2? · Why isn't ArTST "zero-shot" truly zero-shot? · Why CE rather than CTC for ArTST? · Why 23 speakers matters / what did augmentation buy (S2)? · What does `val_mini` guarantee? · Why only one seed? · Why is cross-paper WER not comparable? · What would KenLM/LM fusion add?

---

## 9. Config Deltas (the *only* edits allowed to locked yaml; Reviewer diff-checks)

`configs/data_config.yaml` — **no changes.**

`configs/whisper_config.yaml`
| Key | Change | Reason |
| :-- | :-- | :-- |
| `model.freeze_feature_encoder` | keep `true`; **semantics clarified** = freeze `conv1/conv2/embed_positions` (Whisper has no wav2vec-style CNN encoder) | Matches Paper 1's "feature extraction layer frozen" intent |
| `model.dropout: 0.1`, `model.spec_augment: {mask_time_prob: 0.05, mask_time_length: 10, mask_feature_prob: 0.05, mask_feature_length: 10}` | **add** | §7.1 regularization |
| `training.optim: adamw_torch_fused`, `max_grad_norm: 1.0`, `early_stopping_threshold: 0.1`, `eval_subset: val_mini`, `dataloader_prefetch_factor: 4` | **add** | §4.2 |
| `training.gradient_checkpointing` | now overridden by `hardware_profiles` (a100=false, l4=true) | D4 / speed |
| `training.gradient_checkpointing_kwargs: {use_reentrant: false}` | **add** (always passed) | B1 — reentrant checkpointing + frozen conv stem → no encoder grads |
| `hardware_profiles: {a100: {…}, l4: {…}}` | **add** | §7.2 |
| `n_shot_schedule` | keep; **add** stretch entries `whisper_4h_noaug` (`augmentation: false`), `whisper_1h_seed43`, `whisper_1h_seed44` | S2, S3 |
| `training.label_smoothing_factor` | **do not add** | D7 |

`configs/artst_config.yaml`
| Key | Change | Reason |
| :-- | :-- | :-- |
| `model.freeze_feature_encoder` | **`false` → `true`** | Same regularizer family as Track A and Paper 1; 23-speaker overfitting at the raw-waveform front-end; makes the comparison architecture/pretraining-driven, not regularization-driven |
| `training.eval_subset: val_mini`, `early_stopping_threshold: 0.1`, `group_by_length: true` | **add** | §5.2 |
| `hardware_profiles` | **add** | §7.2 |
| `runs` | **add** `artst_full_lr2e5` (`learning_rate: 2.0e-5`); stretch `artst_4h`, `artst_16h` (manifests already exist) | insurance / S1 |
| `decoding.greedy.max_length`, `decoding.beam.max_length`, `decoding.beam_paper.max_length` | **`200` → `450`** (all three; = SpeechT5 `max_text_positions`) | Character-level output: 15–30 s Test 2–4 clips exceed 200 chars and were truncated (counted as deletions). `training.generation_max_length` stays 200 (val clips ≤ 15 s) |
| `decoding.beam_paper` (num_beams 10) | keep | paper/model-card setting |

`requirements.txt` (one-line delta): `transformers>=4.41.0,<5.0.0` → **`transformers>=4.46.0,<5.0.0`** — required for `Trainer(processing_class=…)` (B3). `pyproject.toml` inherits it (§3.1).

---

## 10. Reviewer Acceptance Gates (binary PASS/FAIL; evidence must be committed or linked)

**G0 — Environment & contract freeze (Fri 09:30)**
- [ ] `pytest tests/test_normalizer.py tests/test_data_leakage.py` green on a fresh Colab runtime.
- [ ] Drive reachable from all 4 accounts with write access (2 TB, confirmed) and ≥ 100 GB free; folders `checkpoints/ predictions/ deliverables/` exist.
- [ ] `results/manifests_summary.json` numbers match §1 (28,407 / 2,442 / 2,484 clips; 23 / 62 / 642 speakers; overlaps 0).
- [ ] `sentence_overlap_report` (train↔val, train↔test) number recorded in `results/comparison/sentence_overlap.json`; Test-1 value reproduces the **15.50 %** verified on disk (reported, not hidden).
- [ ] Branches created per REPO_STRUCTURE §3; `main` protected.

**G1 — Metrics core (Fri 12:30)**
- [ ] `pip install -e .` + `pytest tests/test_metrics.py tests/test_train_data.py` green (all 18 cases of §3.2, incl. empty-hyp fast path, tuple predictions, normalizer binding) + `tests/test_inference_utils.py` (`parse_decoding_mode`: `greedy` / `beam` / `beam_<k>`; dtype cast keeps `attention_mask` long); `ruff` clean.
- [ ] `cv18_val_mini.csv` committed; ⊂ `cv18_val`; 1,000 rows; 0 speaker overlap with train.
- [ ] `build_hf_compute_metrics` signature exactly as §3.2 (Track A/B import it unchanged).

**G2 — Evaluation stack + code audit (Fri 20:00)**
- [ ] Synthetic-JSONL dry run: `write_error_report`, `make_all_figures`, `aggregate_results` produce all outputs.
- [ ] `benchmark_runner --model whisper_small_0h --tests test_1_cv18 --max-samples 50` completes; JSON matches §2.4 keys; `check_matrix` reports missing cells correctly.
- [ ] **Interface conformance test** (`tests/test_interfaces.py`): both infer modules expose `load_transcriber`, `transcribe_audio` with the §2.2 signature and return the 5 contract keys (mock model OK).
- [ ] Code review checklist: no hard-coded hyper-parameters (all from yaml); no logic in notebooks; no duplicate metric/normalizer code (one `get_normalizer`); no secrets committed. *(Training-safety checks moved to G3 — they must pass before any long GPU launch.)*

**G3 — Smoke & pilot (Fri 15:00 smoke / 16:00 pilot)**
- [ ] Smoke run on real GPU finishes train+eval+`final_best` save for **both** tracks; `samples_per_sec` recorded; §7.3 recalibrated in this file (commit "plan: recalibrate runtimes").
- [ ] **Pre-launch training-safety checklist (all must pass BEFORE any long GPU run; automated in `tests/test_training_safety.py` + one smoke-time runtime assert each):**
  - [ ] **No augmentor on val/test:** val/eval datasets are built without `WorkerSeededAugmentor`; test fails if `make_*_transform(..., augmentor!=None)` is used for any eval split.
  - [ ] **`labels == reference_norm`:** decoded label ids of 50 random train rows equal `reference_norm` (Whisper: after stripping prefix/EOT; ArTST: after `</s>`).
  - [ ] **Test 1–4 never loaded in `train_*.py`:** static grep for `cv18_test`, `load_test_dataset`, `test_[1-4]_` in `src/*_track/train_*.py` = 0 hits, plus runtime assert that every dataset fed to the Trainer has `dataset` field ∈ {`cv18_train`, `cv18_validation`}.
  - [ ] **Fresh base checkpoint + seed per run:** `train_one_run` calls `set_global_seed(seed)` then loads the *base* HF id (log `model.name_or_path`); two consecutive smoke runs in one process start from identical initial weights (hash equal).
  - [ ] **Whisper gradient flow (B1):** `grad_norm_encoder_layer0_step1 > 0` with `gradient_checkpointing_kwargs={"use_reentrant": False}` (G3 smoke log + slow test).
  - [ ] **Config sanity (B2/B3):** `model.config.use_cache is False` in training; Whisper `generation_config` has `language="arabic"`, `task="transcribe"`, `forced_decoder_ids is None`, `use_cache=True`; zero-shot keeps stock `suppress_tokens`, `begin_suppress_tokens` never cleared; ArTST Trainer has `length_column_name="input_length"` and `processing_class` set; `input_length` is int.
- [ ] **Reload test (W4):** after the smoke run, `load_transcriber(<run>/final_best)` works from a *fresh process* for both tracks and reproduces the in-memory transcription of one clip exactly. ArTST `final_best/` contains weights, processor config, **tokenizer incl. `spm_char.model`**, and `trainer_state.json`; Whisper `final_best/` contains weights, processor, `generation_config.json`, `trainer_state.json`.
- [ ] Collator tests pass: `-100` exactly on padding; no SOT at label start (Whisper); ArTST mask present (`long`) and padding-invariance < 1e-3; transform passthrough guard tests pass for both tracks.
- [ ] `tokenizer_coverage_report`: `<unk>` < 0.5 %, round-trip ≥ 99.5 % on normalized train text.
- [ ] `whisper_1h` pilot: val_mini WER at the last eval < WER at the first eval; `train_summary.json` complete; `resume` verified by killing the runtime once.
- [ ] `artst_zeroshot` Test-1 JSON exists, WER < 100 %.

**G4 — Training complete (Sat 08:00)**
- [ ] `final_best/` + `train_summary.json` for 6 Whisper runs, `artst_full`, `artst_full_lr2e5`; `save_total_limit=2` checkpoints retained (cleanup not run unless `--cleanup`).
- [ ] Each summary has `best_step`, `val_full_wer/cer`, `train_probe_wer`, `early_stopped`, GPU, library versions, seed.
- [ ] No run trained on anything other than its locked manifest (summary logs manifest path + clip count: 839/1,704/3,456/6,959/13,980/28,407).
- [ ] Reported `artst_full` chosen by the pre-registered rule (best val_mini WER), noted in `results/artst/selection.json`.

**G5 — Benchmark matrix (Sat 14:00)**
- [ ] `check_matrix` exit 0 for Tier 1; Tier 2/3 present or the omission is recorded in the scope-cut log.
- [ ] Test-set sizes logged: T1 = 2,484 clips / 2.999 h; T2/T3/T4 exact hours + clip counts; `n_clips_truncated_30s` reported.
- [ ] Same code path for both families (`benchmark_runner`, same normalizer, same 30 s cap).
- [ ] Spot-check: recompute WER for 3 random JSONLs with `jiwer` independently → matches JSON to 0.01.
- [ ] Latency JSONs (batch-1) exist for the 4 headline models.

**G6 — Demo (Sat 20:00)**
- [ ] Notebook 04 prints a working public URL on a fresh Colab runtime; mic + upload both work.
- [ ] Side-by-side Whisper vs ArTST output, greedy/beam toggle, per-model latency shown; N-shot variant dropdown works.
- [ ] Edge cases: no audio, silence, > 30 s, 8 kHz upload, stereo, one model failing — no crash, clear message.
- [ ] Offline run on RTX 3070 with local checkpoints verified (or scheduled Sunday 21:00 at the latest).

**G7 — Analysis & figures (Sat 23:00)**
- [ ] All figures in §3.2 `make_all_figures` exist in `results/figures/` at 200 dpi, labelled with N, speakers, decoding mode.
- [ ] `headline_table.md` numbers trace to `all_metrics.csv` (no hand-typed numbers); paired-bootstrap results saved.
- [ ] Fairness table has `n_clips`/`n_speakers` per group and small-group flags; groups carry the actual labels (`male_masculine`, `female_feminine`, `unknown`; age incl. `fourties`); wording avoids causal claims.
- [ ] **Seen-vs-unseen prompt table** (`seen_unseen_breakdown`) exists for every headline model on Test 1 (seen ≈ 15.50 % of clips); the report quotes the *unseen-prompt* WER alongside the headline Test-1 WER, and the N-shot-curve figure is also produced for the unseen subset.
- [ ] Draft text for each of the 6 findings (§8.1) states the 23-speaker confound, single-seed caveat (D10), and ArTST-0 caveat (D6).

**G8 — Freeze & final audit (Sun 13:00)**
- [ ] `git tag results-freeze`; working tree clean; `pytest` green on `main`.
- [ ] **From-scratch reproduction:** re-run 200 Test-1 clips of `whisper_small_full` → per-clip predictions identical to stored JSONL (greedy, fixed dtype).
- [ ] README results tables auto-generated from `all_metrics.csv`; Drive links for `final_best` checkpoints present and accessible by view-only link.
- [ ] `docs/TECHNICAL_REPORT.md` discloses: D5 (CE vs CTC), D6, D8, D10, single-seed, val_mini, 70 % unknown gender metadata.

**G9 — Rehearsal readiness (Sun 21:00)**
- [ ] Timed 10-min run-through ≤ 10:00 twice; every team member presents their track and can answer the §8.2 questions.
- [ ] Demo video (≤ 5 min), slides (`.pptx` + `.pdf`) in `deliverables/` on Drive and on two laptops.
- [ ] `git tag v1.0-defense` pushed; fallback demo path verified.

---

## 11. Risk Register

| ID | Risk | Likelihood | Mitigation / Fallback |
| :-- | :-- | :-- | :-- |
| R1 | Colab disconnect mid-run | High | `save_steps` = `eval_steps`; `get_last_checkpoint` resume; keep tab open; relaunch cell is idempotent |
| R2 | OOM on L4 | Med | grad-ckpt on; OOM ladder bs 16→8 + accum 4 |
| R3 | Drive sync lag / partial writes | Low | 2 TB Drive (no quota risk); D9 keeps checkpoints; verify `final_best/` reload (G3) and file sizes before launching benchmarks |
| R4 | `google/fleurs` or Casablanca loader failure (`datasets<4`, remote-code, parquet fallback) | Med | Pre-warm cell Friday; T4 is bonus → drop first in ladder; T2 parquet-branch fallback already in `dataset_builder` |
| R5 | ArTST bf16 instability | Low–Med | fp32 + TF32 fallback (§5.2) |
| R6 | ArTST `<unk>` on digits/`%`/`@`/rare chars | Med | `tokenizer_coverage_report` at G3; if > 0.5 % report and map nothing (scoring is on normalized text; unk chars count as errors for *both* ArTST runs equally) |
| R7 | Whisper hallucination/repetition loops on dialects | High (Paper 1: WER > 100 %) | Reported as a finding (`hallucination_report`); raw model for benchmarks; guard only in demo |
| R8 | Compute-unit exhaustion | Low–Med | Use L4 for short runs, A100 only for `whisper_full`/benchmarks; monitor Resources panel |
| R9 | Test-1 gains partly from CV prompt overlap (**15.50 %, verified**) | Med (realized) | `seen_unseen_breakdown` is **mandatory**, not conditional; unseen-prompt WER is quoted with every Test-1 headline; G0/G7 enforce it |
| R10 | Seed noise mistaken for trend | Med | D10; S3 seed probe; adjacent-point claims need > 1.5 abs-pts or CI separation |
| R11 | Schedule slip | Med | Hard gates; scope-cut ladder; Sunday 09:00 freeze is non-negotiable |
| R12 | Colab GPU unavailable on Monday | Med | Offline RTX 3070 demo + recorded video |

---

## 12. Ownership Matrix & Definition of Done per Wave

| Deliverable | Owner (Builder) | Reviewer gate |
| :-- | :-- | :-- |
| `pyproject.toml`, `metrics.py`, `test_metrics.py`, `train_data.py` | Yousef | G1 |
| `error_analysis.py` | Adham | G2 |
| `benchmark_runner.py` | Abanoub | G2 |
| `plot_results.py` | Begad | G2 |
| `model_whisper.py`, `train_whisper.py`, notebook 01 | Abanoub | G2/G3/G4 |
| `infer_whisper.py` | Yousef | G2/G5 |
| `model_artst.py`, `train_artst.py`, notebook 02 | Begad | G2/G3/G4 |
| `infer_artst.py` | Adham | G2/G5 |
| notebook 03 | Abanoub + Begad | G7 |
| `gradio_demo.py`, notebook 04 | Yousef + Adham | G6 |
| `README.md`, `TECHNICAL_REPORT.md`, `PRESENTATION_GUIDE.md`, slides, video | All 4 | G8/G9 |

**Definition of Done (any module):** matches the signature in this file · reads all hyper-parameters from yaml · has a test or a gate check · no logic in notebooks · `ruff` clean · merged via PR into `shared/core` or its track branch · Reviewer gate ticked in the PR description.

```mermaid
flowchart TD
    W1["Wave 1: metrics, tests, pyproject, train_data"] --> W1b["Wave 1b: error_analysis, benchmark_runner, plot_results"]
    W1 --> A["Wave 2A: whisper model/train/infer"]
    W1 --> B["Wave 2B: artst model/train/infer"]
    A --> SA["Smoke + pilot (G3)"] --> TA["Whisper runs: 1h-16h-Full"]
    B --> SB["Smoke + zero-shot (G3)"] --> TB["ArTST Full + LR insurance"]
    W1b --> BM["Benchmark matrix (G5)"]
    TA --> BM
    TB --> BM
    BM --> W3["Wave 3: notebook 03 + figures (G7)"]
    A --> D["Gradio demo (G6)"]
    B --> D
    W3 --> F["Freeze, report, rehearsal (G8, G9)"]
    D --> F
```

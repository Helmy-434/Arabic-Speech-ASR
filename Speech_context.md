# Arabic ASR Project, Phase 2: Shared Context

Read this file first. It is the single source of truth for the team. If your work conflicts with this file, stop and ask the team before changing anything in `common/` or the interfaces below.

## 1. Project in brief

- **Course project:** Speech Recognition System, Phase 2 (implementation and presentation).
- **Goal:** a WORKING Arabic ASR system (real code, not conceptual) with a demo and an evaluation.
- **Chosen paper:** Toyin et al., "ArTST: Arabic Text and Speech Transformer" (ArabicNLP @ EMNLP 2023). Code and checkpoints: https://github.com/mbzuai-nlp/ArTST
- **Approach (DECIDED):** Load and continue fine-tuning MBZUAI's official **HuggingFace Transformers** checkpoint `MBZUAI/artst_asr` (`SpeechT5ForSpeechToText`, `model.safetensors`, ~619 MB) on at least 10 hours of **non-MGB-2** Arabic speech. Skip Fairseq entirely.
  - **Explicit divergence from paper (document in README & slides):** In the EMNLP 2023 Fairseq codebase, ArTST fine-tunes from raw `pretrain_checkpoint.pt` using CTC loss. In HuggingFace, `MBZUAI/artst_asr` is an encoder-decoder seq2seq checkpoint (already fine-tuned on MGB-2) trained with **cross-entropy loss on `labels`** (padding masked to `-100`) and decoded autoregressively with `.generate()`.
  - **Optional comparison baseline (Person 3):** Zero-shot evaluate `MBZUAI/artst_asr_v2` (and/or `MBZUAI/artst_asr_v2_qasr` or `whisper-small`) on the exact same `manifests/test.jsonl` to illustrate dialectal generalization. **Contamination check:** before comparing, confirm that a comparison model was not trained on your test data (e.g., `artst_asr_v2_qasr` has seen QASR, so do not use a QASR-derived test set for it).
- **Verify before relying on it:** the HuggingFace specifics in this file (vocab size, token IDs, repo IDs, version pins, dataset hosting) are written from the model cards and repos and may be out of date. Check them against the actual checkpoint (`print(model.config)`, `len(tokenizer)`, decode a few samples) and report any mismatch to the team instead of silently working around it.

### Phase 2 requirements (from the brief)

1. Data preprocessing pipeline: audio loading and resampling, feature extraction (`SpeechT5FeatureExtractor` on 16 kHz raw waveform), normalization and augmentation, text preprocessing.
2. Model: adapt or fine-tune the core architecture of the chosen paper (`MBZUAI/artst_asr`).
3. Training module: training loop with loss, validation monitoring, checkpointing, LR scheduling.
4. Inference module: batch or real-time transcription, greedy or beam search, LM optional.
5. Evaluation module: WER and CER, error analysis, per-dialect breakdown if the data has dialect labels.
6. Demo UI (Gradio or Streamlit): upload audio or record speech, show the transcript.
7. At least 10 hours of real speech data (**NOT MGB-2**, to avoid train/test contamination with `MBZUAI/artst_asr`). Recommended: Common Voice Arabic (mixed male and female speakers) or a QASR subset. ClArTTS (11.2 h train) is possible but single-speaker classical Arabic, so speaker-disjoint splits are impossible with it and it is the less preferred option.
8. Deliverables: codebase, trained weights/checkpoints, summary and documentation, slides, demo video.

## 2. Team split

| Person | Owns | Folder |
|---|---|---|
| **Person 1: Data** | Download and select 10+ h (non-MGB-2), resample, inspect `tokenizer.get_vocab()` and clean text, build manifests and speaker-disjoint splits, write `common/text.py`, `common/audio.py`, `common/schema.py`, optional speed perturbation | `data/`, `common/`, `manifests/` |
| **Person 2: Training** | Load `MBZUAI/artst_asr` via HuggingFace, seq2seq fine-tuning loop (`labels` with `-100` mask, `fp16`, grad accum), LR schedule, validation, checkpointing (`model` + `processor`), run GPU jobs, save weights | `train/`, `checkpoints/` |
| **Person 3: Inference, eval, demo** | Cached `transcribe()`, greedy decoding (beam optional), WER/CER + Sub/Ins/Del evaluation, error/dialect/gender/duration analysis, zero-shot comparison (`artst_asr` vs fine-tuned vs optional `artst_asr_v2`/`whisper-small`), Gradio app, demo video | `eval_demo/` |

Shared: README, slides (each person does their own segment), and final packaging.

## 3. Repo layout

```text
arabic-asr/
├── common/                 # shared by everyone; change only by team agreement
│   ├── text.py             # normalize_text() (+ optional normalize_text_relaxed())
│   ├── audio.py            # load_audio()
│   └── schema.py           # shared field-name constants / TypedDicts
├── data/                   # Person 1 (raw/ and wav/ are gitignored)
├── train/                  # Person 2
├── eval_demo/              # Person 3 (include 3-5 tiny demo clips in eval_demo/samples/)
├── manifests/              # train.jsonl, val.jsonl, test.jsonl, train_tiny.jsonl, val_tiny.jsonl
├── checkpoints/            # NOT committed to git; shared via Drive
├── results/                # logs, predictions, metrics, plots
├── config.yaml
├── requirements.txt
└── PROJECT_CONTEXT.md
```

## 4. Shared interfaces (contracts)

### 4.1 Audio standard
- Mono, 16 kHz, WAV (PCM).
- Training/eval clips between **1.0 and 15.0 s** (ArTST pre-training capped speech at ~15.6 s).
- **ONE loader:** `common/audio.py: load_audio(path: str, target_sr: int = 16000) -> np.ndarray` returning a **1D `np.ndarray`**, `dtype=np.float32`, mono, 16 kHz, values in `[-1.0, 1.0]`. Nobody re-implements resampling.
- For live UI uploads longer than 15 s, Person 3 either truncates with a UI warning or chunks into <=15 s windows before calling the model.

### 4.2 Text normalization (the most important contract)
One function, used for training targets, evaluation references, AND model outputs. If these differ, WER is meaningless.

```python
# common/text.py
def normalize_text(s: str) -> str:
    """
    1. Remove all Arabic diacritics (tashkeel U+064B..U+065F, U+0670, tatweel U+0640).
    2. Strip punctuation except '@' and '%'.
    3. Map digits to match the exact digit set present in MBZUAI/artst_asr's
       tokenizer.get_vocab() (Person 1 verifies in hour 0 and locks the mapping here
       so digits never turn into <unk>).
    4. Collapse consecutive whitespace and strip leading/trailing spaces.
    """
```

- **Orthography rule (must be explicit):** In `normalize_text()`, preserve or normalize alef/hamza (`أ إ آ`), `ى`, and `ة` **identically** to how `MBZUAI/artst_asr` decodes them (check 20 decoded outputs in hour 0). Do NOT leave it unstated.
- Optional secondary function: `normalize_text_relaxed(s: str) -> str` (adds `أ/إ/آ -> ا`, `ى -> ي`, `ة -> ه`) may be used **only** to report a *secondary* `wer_relaxed` / `cer_relaxed` field in `metrics.json`, never replacing primary WER/CER.
- `normalize_text` must be **idempotent**: `normalize_text(normalize_text(x)) == normalize_text(x)`, because both `transcribe()` and `evaluate.py` may apply it.
- Include a self-check (`if __name__ == "__main__":`) with 5-8 Arabic test strings covering diacritics, digits, punctuation, `@`/`%`, and whitespace, plus an assert for idempotence. Persons 2 and 3 only import from `common/text.py`.

### 4.3 Manifest format
JSONL, one utterance per line, in `manifests/`:

```json
{"id": "cv_000123", "audio_path": "data/wav/cv_000123.wav", "text": "normalized transcript", "duration": 4.2, "dialect": "MSA", "gender": "F", "speaker_id": "spk_42", "split": "train"}
```

- Required keys (never omit): `id`, `audio_path`, `text`, `duration`, `dialect`, `gender`, `speaker_id`, `split`.
- Use `"unk"` when `dialect`, `gender`, or `speaker_id` is unknown.
- `text` is already normalized via `common.text.normalize_text`.
- **Drop** any utterance whose normalized `text` is empty (empty references break `jiwer`). Also drop or flag utterances containing characters outside the tokenizer vocabulary, since those become `<unk>` in the training targets.
- `audio_path` is relative to the repo root with forward slashes (`/`).
- No audio file appears in two splits; splits are speaker-disjoint wherever `speaker_id != "unk"`.
- Deliver `manifests/train_tiny.jsonl` and `manifests/val_tiny.jsonl` (200-500 utterances total) first; full splits go to `train.jsonl`, `val.jsonl`, `test.jsonl`.
- **Common Voice mapping:** use the `client_id` field as `speaker_id` and the Common Voice gender field as `gender` (`male` -> `M`, `female` -> `F`, missing -> `unk`). Build the training set from a mix of male and female speakers; a male-only or female-only subset makes the `by_gender` analysis meaningless. Common Voice Arabic has no reliable dialect labels, so `dialect` will mostly be `MSA` or `unk` unless another source provides it.
- **Common Voice 2026 download note:** Official Common Voice Scripted Speech 26.0 downloads are hosted on Mozilla Data Collective (`mozilladatacollective.com`; e.g., Arabic Male validated subset alone is ~11 h 7 min / 236 MB). On HuggingFace, `deepdml/common_voice_26_0` is gated (accept terms + `trust_remote_code=True`), and `MohamedRashad/common-voice-18-arabic` is an older mirror.

### 4.4 Model, loader, and checkpoint contract (HuggingFace — RESOLVED)
- **Base checkpoint:** `MBZUAI/artst_asr` (ArTST v1, `SpeechT5ForSpeechToText`, `model.safetensors` 619 MB, `vocab_size: 98`, `pad_token_id: 1`, `decoder_start_token_id: 2`, saved with `transformers==4.45.1`).
- **Known upstream repo traps (DO NOT copy these blindly):**
  - Ignore `from custom_tokenizer import CustomTextTokenizer` shown in the auto-generated HF model cards—no `custom_tokenizer.py` file exists; `spm_char.model` and `tokenizer_config.json` are already inside `MBZUAI/artst_asr`.
  - If loading ArTST v2 for comparison, the real HF repo ID is `"MBZUAI/artst_asr_v2"` (`vocab_size: 114`), NOT `"mbzuai/artst-v2-asr"` (typo in the GitHub README).
- **Canonical loader (use everywhere):**

```python
from transformers import SpeechT5ForSpeechToText, SpeechT5Processor, SpeechT5Tokenizer

tokenizer = SpeechT5Tokenizer.from_pretrained(checkpoint)
processor = SpeechT5Processor.from_pretrained(checkpoint, tokenizer=tokenizer)
model = SpeechT5ForSpeechToText.from_pretrained(checkpoint).to(device)
```

- **Training loss note:** Tokenize targets with `processor(text_target=...)` and mask padding tokens in `labels` to `-100`. Get `input_values` (16 kHz waveform) via `processor(audio=..., sampling_rate=16000)`, then call `outputs = model(input_values=..., labels=...)` and use `outputs.loss` (cross-entropy), NOT `CTCLoss`.
- **fp16:** if the loss becomes NaN or inf, switch to fp32 and lower the learning rate.
- **Checkpoints saved by Person 2:** Save **both** `model.save_pretrained(out_dir)` and `processor.save_pretrained(out_dir)` (plus `tokenizer`) into `checkpoints/<run_name>/best/` and `checkpoints/<run_name>/last/`, along with `run_info.json` (`base_model`, `transformers_version`, `steps`, `epochs`, `lr`, `batch_size`, `grad_accum`, `train_hours`, `seed`, `best_val_wer`).
- Swapping models is a single path change in `config.yaml`:

```yaml
model:
  backend: huggingface_speecht5
  base_checkpoint: MBZUAI/artst_asr
  checkpoint: checkpoints/run1/best       # or MBZUAI/artst_asr for zero-shot
  transformers_version: "4.46.3"
  fallback_checkpoint: openai/whisper-small
data:
  train_manifest: manifests/train.jsonl   # use train_tiny.jsonl for debugging
  val_manifest: manifests/val.jsonl
  test_manifest: manifests/test.jsonl
  sample_rate: 16000
  min_duration: 1.0
  max_duration: 15.0
train:
  output_dir: checkpoints/run1
  lr: 5.0e-5
  scheduler: linear                       # linear | cosine | constant_with_warmup
  warmup_steps: 100
  seed: 42
  batch_size: 4
  grad_accum: 4
  max_steps: 2000
  eval_steps: 200
  save_steps: 200
  fp16: true
decode:
  mode: greedy                            # greedy | beam
  num_beams: 1
```

### 4.5 Inference API (owned by Person 3)

```python
# eval_demo/transcribe.py
def transcribe(audio_path: str, checkpoint: str | None = None) -> dict:
    """
    Loads checkpoint from config.yaml if checkpoint is None.
    MUST cache loaded (model, processor) in memory keyed by (checkpoint, device)
    so batch evaluation and Gradio do not reload 619 MB per call.
    Uses common.audio.load_audio() and common.text.normalize_text().
    Returns {"text": str, "confidence": float | None}.
    """
```

- Gradio `gr.Audio` components must use `type="filepath"` so they call `transcribe(path)` directly.
- Person 3 ships a stub returning a fixed string in hour 0, then swaps in the real cached HuggingFace implementation without changing the signature.
- **Decoding limits:** autoregressive decoding can loop or run away. Cap `max_new_tokens` in proportion to the clip duration (and never above a fixed ceiling), and `no_repeat_ngram_size` may be tried if repetition appears.
- **`confidence` definition (use this one everywhere):** `exp` of the mean token log-probability of the generated sequence (obtained with `output_scores=True` / `compute_transition_scores`), in `[0, 1]`; return `None` if it cannot be computed.

### 4.6 Evaluation output
`python eval_demo/evaluate.py --manifest manifests/test.jsonl --checkpoint <path> --out results/<run_name>/` writes:
- `predictions.jsonl`: `{"id": str, "reference": str, "hypothesis": str, "dialect": str, "gender": str, "duration": float}`
- `metrics.json` (rates as decimals in `[0.0, ...]`, e.g., `0.182`, NOT `18.2`):

```json
{
  "checkpoint": "checkpoints/run1/best",
  "num_samples": 1200,
  "wer": 0.182,
  "cer": 0.084,
  "wer_relaxed": null,
  "cer_relaxed": null,
  "errors": {"substitutions": 0, "deletions": 0, "insertions": 0, "hits": 0},
  "by_dialect": {"MSA": {"n": 1200, "wer": 0.182, "cer": 0.084}},
  "by_gender": {"M": {"n": 700, "wer": 0.19, "cer": 0.09}, "F": {"n": 500, "wer": 0.17, "cer": 0.08}},
  "by_duration": {"1-4s": {"n": 0, "wer": 0.0}, "4-7s": {"n": 0, "wer": 0.0}, "7-15s": {"n": 0, "wer": 0.0}}
}
```

Metrics are computed with `jiwer==4.0.0` on `normalize_text(reference)` vs `normalize_text(hypothesis)`.
Optional Whisper comparison (openai/whisper-small) uses a separate AutoProcessor/AutoModelForSpeechSeq2Seq branch rather than the SpeechT5 loader in Section 4.4.

### 4.7 Training log contract
Person 2 appends to `results/<run_name>/train_log.csv` with header:
`step,train_loss,val_loss,val_wer,lr`
(leave `val_loss`/`val_wer` empty on non-eval steps).

## 5. Environment and git rules

- **Python 3.10 or newer** (match what Colab/Kaggle provide). Core packages in `requirements.txt`: `transformers==4.46.3`, `sentencepiece`, `soundfile`, `jiwer==4.0.0`, `gradio`, `accelerate`, `pyyaml`, `numpy`.
  - Keep Colab/Kaggle's preinstalled CUDA `torch`/`torchaudio` instead of overwriting them via `pip`.
- One branch per person, one folder per person. PRs (reviewed by the team) are required for changes to `common/` or `config.yaml` keys.
- Audio and checkpoints go in the shared Drive folder, never in git (exception: 3-5 small demo WAVs in `eval_demo/samples/`, <5 MB total).

## 6. Scope cuts (intentional)

- ~10 h of non-MGB-2 data (Common Voice Arabic with mixed genders is fastest). Optional speed perturbation only.
- Short seq2seq fine-tune (a few thousand steps, not full pre-training or 300K Fairseq updates). Report resulting WER honestly.
- No LM by default. Greedy decoding first; beam search (`num_beams: 4`) optional once greedy works.
- Dialect breakdown only if the chosen data has dialect labels.

## 7. Risks and fallback

1. **Upstream snippet mismatches:** Never copy `CustomTextTokenizer` from HF model cards or `"mbzuai/artst-v2-asr"` from the GitHub README; use the exact snippet in Section 4.4.
2. **Fallback if `SpeechT5ForSpeechToText` training stalls or diverges by hour 4:** Fine-tune `openai/whisper-small` through HuggingFace instead and present it honestly as an adaptation with ArTST as the reference paper. All contracts stay identical except Person 2's loader.
3. **Safety net:** `MBZUAI/artst_asr` is already fine-tuned for Arabic ASR. If your fine-tune degrades WER, report both scores honestly and demo whichever checkpoint actually performs better on your test split.

## 8. Rules for AI agents working in this repo

- Treat Sections 4 and 5 as binding contracts. Do not change field names, function signatures, file formats, or paths without asking the human first.
- Never re-implement audio loading or text normalization; import from `common/`.
- Only edit files inside your person's folder. If a change to `common/` or another person's folder is needed, describe it to the human instead of making it.
- Do not copy `CustomTextTokenizer` or Fairseq imports—use HuggingFace `transformers==4.46.3` with `SpeechT5ForSpeechToText` as specified in Section 4.4.
- Do not commit audio, checkpoints, or large files (tiny clips in `eval_demo/samples/` only).
- Do not invent results. Report the WER/CER that `evaluate.py` actually produced, and flag anything suspicious (e.g., WER near 0% or >100%).
- Keep code documented and structured; the course grades code quality.

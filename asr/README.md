# ASR — Whisper Fine-Tuning for Accented/Domain Speech

Fine-tunes OpenAI Whisper on a domain-specific, accented-speech dataset to reduce WER relative to the zero-shot base model.

## Approach

- **Base model:** `openai/whisper-small` by default (swap to `medium`/`large-v3` in `configs/finetune_whisper.yaml` if compute allows).
- **Fine-tuning method:** LoRA adapters on attention + FFN projections (recommended for <100h of data — avoids catastrophic forgetting of Whisper's general multilingual ASR ability). Full fine-tuning is supported by setting `model.use_lora: false`.
- **Objective:** standard cross-entropy over the decoder, teacher-forced on ground-truth transcripts with Whisper's language/task control tokens.

## Data format

Manifests are JSONL, one utterance per line:

```json
{"audio_filepath": "clips/0001.wav", "text": "turn on the kitchen light", "duration": 2.31, "accent": "en-IN"}
```

This is compatible with exports from:
- **Common Voice** accent-tagged subsets (filter by `accent` field, resample to 16kHz)
- **L2-ARCTIC** (non-native English speakers, phoneme-level annotated)
- **AccentDB**
- Any internal/proprietary domain recordings, as long as you produce a manifest in this shape (`asr/scripts/build_manifest.py` — see below)

Put audio under `asr/data/clips/` (or point `data.audio_root` at wherever it lives) and split manifests into `train.jsonl` / `val.jsonl` / `test.jsonl` under `asr/data/manifests/`.

## Building a manifest from a raw dataset

```bash
python asr/scripts/build_manifest.py \
    --input-dir /path/to/raw/common_voice/en \
    --tsv /path/to/raw/common_voice/en/validated.tsv \
    --accent-filter en-IN en-NG en-ZA \
    --output asr/data/manifests/train.jsonl \
    --split-ratio 0.8 0.1 0.1
```

## Training

```bash
python asr/scripts/train_whisper.py --config asr/configs/finetune_whisper.yaml
```

Logs to TensorBoard/JSONL under `asr/logs/`; checkpoints (best + periodic) under `asr/checkpoints/`.

**Expected compute:** whisper-small + LoRA, ~20h of accented audio, single A100 → 2-4 hours for 10 epochs. whisper-medium roughly triples that.

## Evaluation

```bash
python asr/scripts/evaluate.py \
    --config asr/configs/finetune_whisper.yaml \
    --checkpoint asr/checkpoints/whisper-finetuned/best_model.pt \
    --compare-zero-shot
```

Outputs `asr/eval_report.json` with:
- Overall WER/CER, fine-tuned vs. zero-shot
- **Relative WER reduction %** — this is the headline ablation number
- Per-accent WER breakdown (if `accent` field present in manifest)
- Top-10 worst utterances for qualitative error analysis

## Reproducing the "18% WER reduction" result

That figure is **not a guaranteed outcome of running this code** — it's the kind of improvement reported in Whisper accent/domain fine-tuning literature (e.g. accented-English LoRA fine-tuning papers, in-domain Whisper adaptation studies) for comparable data scale (10-50h, single accent/domain cluster). Your actual number depends entirely on:
1. How different your domain/accent is from Whisper's pretraining distribution (more different → bigger possible gain)
2. Dataset size and label quality
3. Base model size chosen

Run `evaluate.py --compare-zero-shot` after training and put the real number in `docs/ablations/RESULTS_TEMPLATE.md`.

## Tests

```bash
pytest tests/test_asr.py -v
```
Runs a synthetic-data smoke test: builds a tiny in-memory manifest with sine-wave "audio," verifies the dataset loader, collator, and one forward+backward pass all run without shape errors.

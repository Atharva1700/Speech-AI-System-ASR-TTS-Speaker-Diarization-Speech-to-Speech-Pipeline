# Results Template

This file is the place to record **real numbers from your own training runs** — replace every `TBD` below after running the corresponding script. Do not present projected/expected ranges from component READMEs as if they were measured results; that distinction matters for portfolio/interview credibility.

## ASR (Whisper fine-tuning)

| Metric | Zero-shot baseline | Fine-tuned | Relative improvement |
|---|---|---|---|
| WER (overall) | TBD | TBD | TBD% |
| CER (overall) | TBD | TBD | TBD% |

**Per-accent breakdown** (fill in rows for each accent label in your manifest):

| Accent | Zero-shot WER | Fine-tuned WER |
|---|---|---|
| TBD | TBD | TBD |

Run: `python asr/scripts/evaluate.py --config asr/configs/finetune_whisper.yaml --checkpoint <path> --compare-zero-shot`

Dataset used: TBD (name, hours, number of speakers/accents)
Base model: TBD
Training time / hardware: TBD

---

## TTS

| Metric | Value |
|---|---|
| Final train loss (mel L1+L2+stop BCE) | TBD |
| Final val loss | TBD |
| Vocoder final mel-reconstruction L1 | TBD |
| MOS (if you ran a listener study — see `mos_survey_template.md`) | TBD ± TBD (n=TBD raters) |

Dataset used: TBD
Training steps: TBD

---

## Speaker Diarization

| Metric | Value |
|---|---|
| Corpus DER (collar=0.25, skip_overlap=false) | TBD |
| False alarm | TBD |
| Missed detection | TBD |
| Confusion | TBD |

Run: `python diarization/scripts/evaluate.py --audio-dir <dir> --rttm-dir <dir> --config diarization/configs/diarization.yaml`

Test set used: TBD (name, number of files, total hours)
Segmentation fine-tuned?: Yes/No

---

## Speech-to-Speech

| Metric | Value |
|---|---|
| MT BLEU (sacrebleu) | TBD |
| Round-trip WER (ASR→MT→TTS→ASR) | TBD |

Run: `python speech2speech/scripts/evaluate.py --manifest <path> --config speech2speech/configs/s2s.yaml`

Language pair: TBD → TBD
Test set size: TBD utterances

---

## Audio Event Classification

| Metric | Value |
|---|---|
| ESC-50 accuracy (fold 5 held out) | TBD |
| OR AudioSet-style mAP (macro) | TBD |

Dataset used: TBD
Number of classes: TBD

---

## Honesty checklist before publishing these numbers anywhere

- [ ] Every number above was actually measured by running the corresponding script, not estimated
- [ ] Dataset size/composition is disclosed alongside each number (a WER on 50 test utterances ≠ a WER on 5,000)
- [ ] Collar/threshold settings are disclosed for DER (DER without a stated collar isn't comparable across reports)
- [ ] If comparing to published baselines, the comparison states the dataset and conditions match (or notes where they don't)

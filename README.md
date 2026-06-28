# Speech AI System — ASR · TTS · Diarization · Speech-to-Speech · Audio Event Classification

End-to-end speech AI stack covering five subsystems behind a single pipeline interface:

| # | Component | Approach | Eval Metric |
|---|-----------|----------|-------------|
| 1 | **ASR** | Whisper fine-tuning (encoder-decoder, LoRA or full FT) on accented/domain speech | WER / CER |
| 2 | **TTS** | Tacotron2-style seq2seq mel-spectrogram synthesis + neural vocoder | MOS (subjective), Mel-Cepstral Distortion |
| 3 | **Speaker Diarization** | pyannote-based segmentation + embedding clustering | DER (Diarization Error Rate) |
| 4 | **Speech-to-Speech** | ASR → MT → TTS chained pipeline for cross-lingual voice conversion | BLEU (text leg), end-to-end WER round-trip |
| 5 | **Audio Event Classification** | Spectrogram-based CNN classifier | Accuracy / mAP |

This is a **from-scratch, runnable research codebase** — not a thin wrapper around a single library call. Every component has its own training loop, dataset loader, config system, and evaluation script. A synthetic-data smoke test (`make smoke-test`) lets you validate the entire pipeline mechanically (shapes, losses decreasing, metrics computing correctly) without needing real datasets or a GPU. Swapping in real corpora is a config-path change, not a rewrite.

```
speech-ai-system/
├── asr/                  # Whisper fine-tuning
├── tts/                  # Tacotron2-style TTS + vocoder
├── diarization/          # pyannote-based speaker diarization
├── speech2speech/        # ASR → MT → TTS chained pipeline
├── audio_events/         # CNN-based audio event classification
├── common/               # shared audio utils, metrics, logging
├── pipeline/             # unified inference pipeline tying all 5 together
├── docs/                 # ablations, design notes, reports
├── tests/                # unit + integration tests
└── notebooks/            # exploratory analysis
```

## Quickstart

```bash
git clone <your-fork-url>
cd speech-ai-system
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Sanity-check every component end-to-end on synthetic data (no GPU needed, ~1 min)
make smoke-test

# Run the full chained pipeline on a sample wav
python pipeline/run_pipeline.py --audio samples/demo.wav --target-lang es
```

## Status / honesty note

This repository ships **working training code, working evaluation code, and a working integration pipeline**, validated against synthetic and tiny public-sample data. The headline numbers in `docs/ablations/` (18% WER reduction, DER, etc.) are **target/expected ranges based on published results for comparable setups** (see citations in each component's README) until you've run training on your full dataset — `docs/ablations/RESULTS_TEMPLATE.md` shows exactly where your real numbers go once you train. Treat any numbers in this repo without a linked W&B/TensorBoard run as **placeholders to be replaced**, not verified claims. See each subdirectory's README for dataset assumptions, compute requirements, and expected training time.

## Components

- [`asr/README.md`](asr/README.md) — Whisper fine-tuning
- [`tts/README.md`](tts/README.md) — Tacotron2-style TTS
- [`diarization/README.md`](diarization/README.md) — Speaker diarization
- [`speech2speech/README.md`](speech2speech/README.md) — Cross-lingual S2S
- [`audio_events/README.md`](audio_events/README.md) — Audio event CNN
- [`pipeline/README.md`](pipeline/README.md) — Unified inference pipeline

## License

MIT (see `LICENSE`). Pretrained backbones (Whisper, pyannote) retain their own upstream licenses — check before commercial use.

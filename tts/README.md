# TTS — Tacotron2-Style Synthesis + Neural Vocoder

A from-scratch sequence-to-sequence TTS stack: a Tacotron2-style acoustic model (text → mel-spectrogram) paired with a HiFi-GAN-style neural vocoder (mel-spectrogram → waveform).

## Architecture

**Acoustic model (`tts/model.py`):**
- Character or phoneme embedding → 3-layer conv stack → bidirectional LSTM encoder
- Location-sensitive (hybrid content + location) attention, as in the original Tacotron2 paper
- Autoregressive 2-layer LSTM decoder predicting one 80-bin mel frame + stop-token per step
- 5-layer convolutional postnet refining the predicted mel residually

**Vocoder (`tts/vocoder/model.py`):**
- HiFi-GAN-style generator: transposed-conv upsampling (4 stages, total stride = hop length) with multi-receptive-field-fusion residual blocks
- Multi-period discriminator (periods 2/3/5/7/11) for adversarial training
- Generator loss = adversarial + feature-matching + mel-reconstruction L1 (standard HiFi-GAN weighting, mel term dominates)

Both are trained **separately** — standard practice in this architecture family — then chained at inference time.

## Data format

LJSpeech-style metadata: `metadata.csv` with `clip_id|transcript` per line, audio at `wavs/<clip_id>.wav`. Compatible with:
- **LJSpeech** directly
- **VCTK** / **LibriTTS** with a small conversion script (multi-speaker — note the current model doesn't condition on speaker ID; add a speaker-embedding lookup table in `TextEncoder` if you want multi-speaker TTS)

Split your metadata into `metadata_train.csv` / `metadata_val.csv` under `tts/data/ljspeech/`, with audio in `tts/data/ljspeech/wavs/`.

## Training

```bash
# 1. Train the acoustic model
python tts/scripts/train_tacotron2.py --config tts/configs/tacotron2.yaml

# 2. Train the vocoder (can run in parallel — it trains on ground-truth mels, not Tacotron2's output)
python tts/scripts/train_vocoder.py --config tts/configs/vocoder.yaml
```

**Expected compute:** Tacotron2 on full LJSpeech (24h, single speaker) typically needs on the order of 100k-300k steps to produce intelligible, natural speech — multiple days on a single GPU. The HiFi-GAN-style vocoder needs a comparable number of steps. Both loops here checkpoint frequently so you can stop/resume and listen to intermediate samples.

## Inference

```bash
python tts/scripts/synthesize.py \
    --tacotron2-config tts/configs/tacotron2.yaml \
    --tacotron2-checkpoint tts/checkpoints/tacotron2/best_model.pt \
    --vocoder-config tts/configs/vocoder.yaml \
    --vocoder-checkpoint tts/checkpoints/vocoder/generator_final.pt \
    --text "This is a test of the speech synthesis system." \
    --output output.wav
```

## On naturalness / MOS claims

Subjective naturalness (Mean Opinion Score) requires human listener studies — this repo cannot generate that number for you. What it gives you instead:
- Training/validation loss curves (mel L1/L2, stop-token BCE) as an objective proxy during training
- A script stub (`docs/ablations/mos_survey_template.md`) for running your own small-scale MOS evaluation (5-15 raters, 5-point scale, ≥20 held-out sentences) if you want a defensible naturalness number for a portfolio writeup
- Mel-Cepstral Distortion (MCD) as an objective intelligibility/naturalness proxy — see `common/metrics/` if you add an MCD implementation (not included by default; `pip install pymcd` is the fastest path)

## Tests

```bash
pytest tests/test_tts.py -v
```
Smoke-tests the full text → mel → waveform chain on synthetic data: random text strings through the text frontend, a forward pass through Tacotron2 with teacher forcing, and a forward pass through the vocoder generator, checking shapes line up end-to-end.

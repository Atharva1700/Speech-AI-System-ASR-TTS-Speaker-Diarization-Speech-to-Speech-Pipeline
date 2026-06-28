# Speech-to-Speech — Cross-Lingual Voice Conversion via Cascaded ASR→MT→TTS

Chains this repo's ASR stage with a pretrained machine translation model and a TTS backend to perform cross-lingual speech-to-speech translation: speak in language A, get synthesized speech in language B.

## Why cascaded, not direct S2ST?

Direct speech-to-speech translation models (e.g. Translatotron-style) need paired cross-lingual *speech* corpora, which are rare and small compared to monolingual ASR/TTS data and parallel *text* corpora. Cascading ASR → MT → TTS lets each stage train on its own abundant data:
- ASR: any monolingual speech+transcript corpus (this repo's `asr/` component)
- MT: massive parallel text corpora (NLLB-200 was trained on this exact problem)
- TTS: monolingual speech+transcript per target language (this repo's `tts/` component, or a pretrained multilingual fallback)

The cost is losing the source speaker's voice/prosody in the output (the target voice is whatever TTS voice you trained/use) and **accumulating errors across three stages** — which is exactly what the round-trip WER metric below is designed to expose.

## Components

1. **ASR** — Whisper (optionally this repo's fine-tuned checkpoint from `asr/`)
2. **MT** — `facebook/nllb-200-distilled-600M` by default (swap for `m2m100` or a larger NLLB checkpoint in `configs/s2s.yaml`); uses FLORES-200 language codes
3. **TTS** — either this repo's internal Tacotron2 (English-only unless you train a target-language Tacotron2 yourself) or `facebook/mms-tts-<lang>` as a pretrained multilingual fallback covering 1000+ languages

## Usage

```python
from speech2speech.pipeline import SpeechToSpeechPipeline, Speech2SpeechConfig

cfg = Speech2SpeechConfig(
    source_lang="eng_Latn", target_lang="spa_Latn", tts_backend="mms"
)
pipeline = SpeechToSpeechPipeline(cfg)
result = pipeline.run("input_english.wav", "output_spanish.wav")
print(result["source_text"], "->", result["translated_text"])
```

## Evaluation

```bash
python speech2speech/scripts/evaluate.py \
    --manifest speech2speech/data/test_manifest.jsonl \
    --config speech2speech/configs/s2s.yaml \
    --target-asr-model openai/whisper-small \
    --output speech2speech/eval_report.json
```

Manifest format (parallel source/target text + source audio):
```json
{"audio_filepath": "clips/en_0001.wav", "source_text": "...", "target_text": "..."}
```

Reports:
- **MT-leg BLEU** (sacrebleu) — translated text vs. reference target text
- **Round-trip WER** — synthesize target speech, transcribe it back with a target-language ASR model, compute WER against the reference target text. This single number captures compounding error from all three stages; a high BLEU with a much higher round-trip WER tells you the TTS stage (or the round-trip ASR's handling of synthetic speech) is the bottleneck, not translation quality.

## Known limitations

- No speaker/prosody preservation — output voice is the TTS voice, not the source speaker's
- MT quality depends entirely on the pretrained NLLB/M2M100 checkpoint; not fine-tuned here
- Internal TTS backend only supports English (whatever language your `tts/` Tacotron2 was trained on); use `tts_backend: "mms"` for other target languages
- Round-trip WER conflates TTS intelligibility with round-trip ASR quality — a true human-evaluation MOS study is the more rigorous way to assess speech-to-speech quality

## Tests

```bash
pytest tests/test_speech2speech.py -v
```
Tests the pipeline's stage-chaining logic with mocked ASR/MT/TTS calls (no model downloads required) to verify text flows correctly between stages and error handling behaves as expected.

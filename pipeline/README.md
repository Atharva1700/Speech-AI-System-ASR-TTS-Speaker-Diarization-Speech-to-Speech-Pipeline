# Unified Pipeline — All Five Components on One Input

`pipeline/run_pipeline.py` is the integration entry point: it runs audio event classification, speaker diarization, ASR, and (optionally) translation + TTS over a single input file, so you can demonstrate the whole system end-to-end with one command instead of stitching component scripts together by hand.

## Usage

```bash
# Transcription + diarization + audio-event tagging only
python pipeline/run_pipeline.py --audio samples/demo.wav

# Full pipeline including cross-lingual speech-to-speech output
python pipeline/run_pipeline.py --audio samples/demo.wav --translate --target-lang spa_Latn

# Using your own fine-tuned ASR checkpoint
python pipeline/run_pipeline.py --audio samples/demo.wav \
    --asr-checkpoint asr/checkpoints/whisper-finetuned/best_model.pt
```

## What it does, stage by stage

1. **Audio event classification** — runs the CNN from `audio_events/` (skipped gracefully with a clear status message if no checkpoint path is given — this is the one stage that needs a model you've trained yourself, since there's no universal pretrained checkpoint shipped here)
2. **Speaker diarization** — runs `diarization/pipeline.py` (needs an accepted HuggingFace token for pyannote's gated models — pass via `--hf-token` or `huggingface-cli login`)
3. **ASR** — transcribes with Whisper (base model by default, or your fine-tuned checkpoint via `--asr-checkpoint`)
4. **Translation** (optional, `--translate`) — runs the transcript through NLLB-200
5. **TTS** (optional, paired with step 4) — synthesizes target-language speech via the MMS pretrained fallback (the internal Tacotron2 backend needs a checkpoint you've trained on `tts/`)

Every stage writes its own status into the final `pipeline_report.json` (`"status": "ok"` / `"skipped"` / `"error"` with a reason) so a partial run is still informative rather than silently incomplete.

## Output

Writes `<output-dir>/pipeline_report.json` with every stage's results, plus `<output-dir>/translated_output.wav` if `--translate` was used.

## This is the integration demo, not a production service

Each call here reloads its model from scratch (no shared model server, no batching, no streaming). That's the right trade-off for "prove every component works together end-to-end" — for actual latency-sensitive deployment, you'd want a persistent model server (see `docs/deployment_notes.md` for a sketch of what that refactor would involve).

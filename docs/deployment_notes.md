# Deployment Notes (Sketch)

`pipeline/run_pipeline.py` is an integration/demo script, not a production service — it reloads every model from scratch on every invocation. This document sketches what would change for a latency-sensitive deployment; it's notes, not implemented code.

## What would need to change

1. **Persistent model server.** Load ASR/diarization/TTS/vocoder/audio-event models once at process startup, keep them resident in GPU memory, and serve requests through a queue (e.g. a FastAPI app with model objects as module-level singletons, or a dedicated inference server like Triton/TorchServe).

2. **Batching.** Whisper and the audio-event CNN both benefit significantly from batched inference; a production service should accumulate requests into micro-batches rather than processing one utterance at a time.

3. **Streaming ASR.** The current ASR stage waits for a complete utterance. Real-time use cases need chunked/streaming decoding — Whisper supports this with overlapping-window inference (see `common/utils/audio.chunk_waveform` as a starting point) but the decoding logic needs to handle partial-hypothesis stitching across chunks.

4. **TTS latency.** Tacotron2's autoregressive decoder is inherently sequential (one frame at a time) — this is the main latency bottleneck in the TTS stage. Non-autoregressive TTS architectures (FastSpeech2-style) trade some quality for much lower latency if real-time synthesis is a hard requirement.

5. **Diarization on long audio.** The current pipeline loads the whole file into memory. Long-form (multi-hour) audio needs chunked processing with cross-chunk speaker-embedding matching to avoid re-numbering speakers at chunk boundaries.

6. **Model versioning / rollback.** Checkpoints should be tagged with the exact config + commit hash that produced them (the `ExperimentLogger` already writes `config.json` alongside checkpoints — extend this to include a git SHA).

## What's already in good shape for this

- Config-driven model loading (swap checkpoints via YAML, no code changes)
- Modular stage boundaries — ASR, diarization, TTS, and audio events are independent code paths, so they can be deployed/scaled separately if needed
- Lazy loading in `speech2speech/pipeline.py` — models load on first use rather than at import time, which is a useful pattern to carry into a server (load on first request to a given stage, then cache).

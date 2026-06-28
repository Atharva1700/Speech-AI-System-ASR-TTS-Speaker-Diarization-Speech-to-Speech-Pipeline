# Sample Audio

Drop a `.wav` file here (e.g. `demo.wav`) to try `pipeline/run_pipeline.py` immediately.

For a quick synthetic plumbing test instead of real audio, run:

```bash
python scripts/generate_sample_data.py --output-dir sample_data --n-samples 20
```

This generates sine-wave "audio" + random transcripts under `sample_data/` for verifying that every training script runs end-to-end (see top-level README's "Quickstart" and `make smoke-test`). It does **not** produce intelligible speech and won't train a usable model — only real datasets will.

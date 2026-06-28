# Speaker Diarization — pyannote-based Segmentation + Clustering

Speaker diarization pipeline: voice-activity segmentation, speaker-embedding extraction, and agglomerative clustering to assign speaker labels — evaluated via Diarization Error Rate (DER).

## Approach

1. **Segmentation:** `pyannote/segmentation-3.0` (pretrained) detects speech-active regions. A fine-tuning script (`scripts/finetune_segmentation.py`) is included for adapting this to your domain (different mic setups, noise profiles, etc.) given a custom RTTM-annotated corpus.
2. **Embedding:** `pyannote/wespeaker-voxceleb-resnet34-LM` (pretrained, VoxCeleb-trained) extracts a speaker embedding per detected speech segment via a sliding window.
3. **Clustering:** Agglomerative clustering on cosine distance between embeddings, with an automatic cutoff threshold (falls back to fixed-k clustering if the threshold collapses everything to one cluster, or exceeds `max_speakers`).

### Why pretrained segmentation/embedding backbones?

Training a speaker-embedding network from scratch that generalizes needs corpora at VoxCeleb scale (thousands of speakers, hundreds of hours) — that's genuinely out of scope for "fine-tune on your own data" and is exactly why pyannote, ECAPA-TDNN, and similar pretrained embeddings are the near-universal starting point in diarization research and production systems. What you *should* fine-tune for your domain is the segmentation/VAD head, since speech/non-speech boundary detection is sensitive to recording conditions — `scripts/finetune_segmentation.py` does exactly that.

## Data format

Reference annotations use the standard **RTTM** format:
```
SPEAKER <uri> 1 <start> <duration> <NA> <NA> <speaker_label> <NA> <NA>
```
Compatible with **VoxConverse**, **AMI**, **DIHARD**, **CALLHOME**, or any corpus you annotate yourself (e.g. with ELAN, exported to RTTM).

## Running diarization

```python
from diarization.pipeline import SpeakerDiarizationPipeline, DiarizationConfig

pipeline = SpeakerDiarizationPipeline(DiarizationConfig(), hf_token="hf_...")
segments = pipeline.diarize("path/to/audio.wav")
# [(0.0, 4.2, "speaker_0"), (4.2, 8.9, "speaker_1"), ...]
```

**Note on access:** pyannote's pretrained models are gated on HuggingFace — you need to accept the user conditions for `pyannote/segmentation-3.0` and the embedding model on huggingface.co, then pass your HF token (`huggingface-cli login` or pass `hf_token` explicitly).

## Evaluation (DER)

```bash
python diarization/scripts/evaluate.py \
    --audio-dir diarization/data/test_audio \
    --rttm-dir diarization/data/test_rttm \
    --config diarization/configs/diarization.yaml \
    --output diarization/eval_report.json
```

Reports per-file and corpus-level DER, broken into false-alarm / missed-detection / speaker-confusion components — matching the standard DIHARD/VoxConverse scoring protocol (0.25s collar by default).

## Fine-tuning segmentation on custom domain audio

```bash
python diarization/scripts/finetune_segmentation.py --config diarization/configs/finetune_segmentation.yaml
```

Needs `train_audio_dir`/`train_rttm_dir` (+ val equivalents) populated with matched `.wav`/`.rttm` pairs.

## Reproducing DER numbers

Published DER baselines (for context, not a guarantee of matching them):
- VoxConverse: state-of-the-art systems report DER in the 4-12% range depending on collar/overlap handling
- AMI meeting corpus: typically higher (10-25%) due to overlapping speech density
- DIHARD (hardest, deliberately adversarial conditions): often 15-30%+

Your number depends heavily on collar setting, overlap handling, and how close your audio is to pyannote's pretraining distribution. Always report your **collar and skip_overlap settings** alongside any DER number — DER without those is not comparable across papers.

## Tests

```bash
pytest tests/test_diarization.py -v
```
Tests the DER metric computation directly against hand-constructed reference/hypothesis segment lists with known expected DER (no model loading required, so this runs without HF model access or GPU).

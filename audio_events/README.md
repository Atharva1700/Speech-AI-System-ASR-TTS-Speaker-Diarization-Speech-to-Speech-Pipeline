# Audio Event Classification — Spectrogram-Based CNN

A VGG-style CNN classifying audio events from log-mel spectrograms. Supports both single-label classification (ESC-50 convention: environmental sounds, 50 classes) and multi-label tagging (AudioSet convention: multiple simultaneous tags per clip).

## Architecture

`audio_events/model.py`: 4 conv blocks (each: conv → BN → ReLU → conv → BN → ReLU → maxpool, channels 64→128→256→512) over the log-mel spectrogram treated as a single-channel image, global average pooling, then a 2-layer classification head. Final layer is softmax (single-label) or sigmoid (multi-label), controlled by `multi_label` in the config.

## Data formats

**ESC-50-style** (single-label): standard ESC-50 CSV (`filename, fold, target, category, ...`) + a directory of 5-second wav clips. 5-fold cross-validation is standard for this dataset (train on folds 1-4, evaluate on fold 5, optionally rotate).

**AudioSet-style** (multi-label): JSONL manifest:
```json
{"audio_filepath": "clips/Y--PJHxphWEs.wav", "labels": ["Speech", "Music"]}
```
Define your label vocabulary in the config (`data.label_vocab`) — use a relevant subset of AudioSet's 527-class ontology rather than the full set unless you have AudioSet-scale data (~2M clips) to support it.

## Training

```bash
# ESC-50 single-label
python audio_events/scripts/train.py --config audio_events/configs/esc50.yaml

# AudioSet-style multi-label
python audio_events/scripts/train.py --config audio_events/configs/audioset_multilabel.yaml
```

Reports validation **accuracy** (single-label) or **mAP, macro-averaged** (multi-label) each epoch, checkpointing the best model.

**Expected compute:** ESC-50 (2000 5-second clips) trains in well under an hour on a single GPU, even a modest one. AudioSet-scale multi-label training depends entirely on how much of the corpus you use — a 10-50k clip subset is reasonable for a single-GPU afternoon.

## Reproducing benchmark numbers

For context (not a guarantee — your number depends on data scale and label set):
- ESC-50 published CNN baselines (without heavy pretraining/transfer) are typically in the 65-85% accuracy range; transfer-learning approaches (e.g. pretrained AudioSet embeddings, PANNs) push past 90%+
- AudioSet mAP for full-ontology models trained on the complete ~2M-clip dataset is typically 0.3-0.45 mAP for strong baselines; on a small subset with a small vocabulary, expect numbers that aren't directly comparable to published full-AudioSet results

## Tests

```bash
pytest tests/test_audio_events.py -v
```
Smoke-tests both single-label and multi-label code paths on synthetic spectrograms, checking the loss decreases over a handful of optimization steps.

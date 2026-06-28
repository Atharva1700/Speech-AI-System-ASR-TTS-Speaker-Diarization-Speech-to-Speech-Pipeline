"""
tests/test_asr.py — tests for the ASR manifest loader and dataset logic.

These tests avoid downloading the actual Whisper model where possible
(manifest parsing, duration filtering) and mark the parts that do need a
real WhisperProcessor as requires_network, since tokenizer/feature-extractor
files come from the Hugging Face Hub on first use.
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asr.data.dataset import ManifestEntry, load_manifest


def write_manifest(path: Path, entries: list[dict]):
    with open(path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def test_load_manifest_parses_entries(tmp_path):
    manifest_path = tmp_path / "manifest.jsonl"
    write_manifest(
        manifest_path,
        [
            {"audio_filepath": "a.wav", "text": "hello", "duration": 1.5, "accent": "en-US"},
            {"audio_filepath": "b.wav", "text": "world", "duration": 2.0},
        ],
    )
    entries = load_manifest(manifest_path)
    assert len(entries) == 2
    assert isinstance(entries[0], ManifestEntry)
    assert entries[0].text == "hello"
    assert entries[0].accent == "en-US"
    assert entries[1].accent is None  # missing field defaults to None


def test_load_manifest_skips_blank_lines(tmp_path):
    manifest_path = tmp_path / "manifest.jsonl"
    with open(manifest_path, "w") as f:
        f.write(json.dumps({"audio_filepath": "a.wav", "text": "hi", "duration": 1.0}) + "\n")
        f.write("\n")
        f.write(json.dumps({"audio_filepath": "b.wav", "text": "bye", "duration": 1.0}) + "\n")
    entries = load_manifest(manifest_path)
    assert len(entries) == 2


@pytest.mark.requires_network
def test_accented_speech_dataset_duration_filter(tmp_path, tmp_audio_file):
    """Requires downloading the Whisper processor/tokenizer on first run."""
    from transformers import WhisperProcessor

    from asr.data.dataset import AccentedSpeechDataset

    manifest_path = tmp_path / "manifest.jsonl"
    write_manifest(
        manifest_path,
        [
            {"audio_filepath": tmp_audio_file, "text": "in range", "duration": 2.0},
            {"audio_filepath": tmp_audio_file, "text": "too long", "duration": 100.0},
        ],
    )

    processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
    dataset = AccentedSpeechDataset(manifest_path, processor, max_duration=30.0)
    assert len(dataset) == 1
    assert dataset[0]["text"] == "in range"


@pytest.mark.requires_network
def test_whisper_collator_pads_correctly(tmp_path, tmp_audio_file):
    from transformers import WhisperProcessor

    from asr.data.dataset import AccentedSpeechDataset, WhisperCollator

    manifest_path = tmp_path / "manifest.jsonl"
    write_manifest(
        manifest_path,
        [
            {"audio_filepath": tmp_audio_file, "text": "short", "duration": 2.0},
            {"audio_filepath": tmp_audio_file, "text": "a much longer transcript here", "duration": 2.0},
        ],
    )

    processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
    dataset = AccentedSpeechDataset(manifest_path, processor)
    collator = WhisperCollator(processor)

    batch = collator([dataset[0], dataset[1]])
    assert batch["input_features"].shape[0] == 2
    assert batch["labels"].shape[0] == 2
    # Shorter sequence should be padded with -100 at the tail
    assert (batch["labels"][0] == -100).any()

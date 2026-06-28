"""
asr/data/dataset.py

Dataset loader for Whisper fine-tuning on domain-specific / accented speech.
Expects a JSONL manifest format (one JSON object per line):

    {"audio_filepath": "data/clips/0001.wav", "text": "turn on the kitchen light", "duration": 2.31, "accent": "en-IN"}

This format is intentionally compatible with NeMo/ESPnet-style manifests and
with Common Voice / L2-ARCTIC-derived exports, so swapping in a real accented
corpus (e.g. Common Voice accent subsets, L2-ARCTIC, AccentDB, or an internal
domain dataset) is a matter of generating a manifest in this shape — no code
changes needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch
from torch.utils.data import Dataset
from transformers import WhisperProcessor

from common.utils.audio import load_audio


@dataclass
class ManifestEntry:
    audio_filepath: str
    text: str
    duration: float
    accent: Optional[str] = None
    speaker_id: Optional[str] = None


def load_manifest(path: str | Path) -> List[ManifestEntry]:
    entries = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            entries.append(
                ManifestEntry(
                    audio_filepath=d["audio_filepath"],
                    text=d["text"],
                    duration=float(d.get("duration", 0.0)),
                    accent=d.get("accent"),
                    speaker_id=d.get("speaker_id"),
                )
            )
    return entries


class AccentedSpeechDataset(Dataset):
    """
    Loads (audio, text) pairs for Whisper fine-tuning. Audio is converted to
    log-mel input features matching the Whisper feature extractor; text is
    tokenized with the Whisper tokenizer including language/task control tokens.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        processor: WhisperProcessor,
        audio_root: Optional[str | Path] = None,
        max_duration: float = 30.0,
        min_duration: float = 0.5,
        language: str = "en",
        task: str = "transcribe",
    ):
        self.processor = processor
        self.audio_root = Path(audio_root) if audio_root else None
        self.language = language
        self.task = task

        all_entries = load_manifest(manifest_path)
        self.entries = [e for e in all_entries if min_duration <= e.duration <= max_duration]
        dropped = len(all_entries) - len(self.entries)
        if dropped > 0:
            print(f"[AccentedSpeechDataset] Dropped {dropped}/{len(all_entries)} utterances outside "
                  f"[{min_duration}, {max_duration}]s duration range.")

    def __len__(self) -> int:
        return len(self.entries)

    def _resolve_path(self, audio_filepath: str) -> Path:
        p = Path(audio_filepath)
        if self.audio_root and not p.is_absolute():
            return self.audio_root / p
        return p

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        wav_path = self._resolve_path(entry.audio_filepath)
        waveform, sr = load_audio(wav_path, target_sr=16000, mono=True)

        input_features = self.processor.feature_extractor(
            waveform.squeeze(0).numpy(), sampling_rate=16000, return_tensors="pt"
        ).input_features[0]

        # Whisper decoder targets: language + task tokens are prepended automatically
        # by the processor's tokenizer when these kwargs are set.
        labels = self.processor.tokenizer(
            entry.text, language=self.language, task=self.task
        ).input_ids

        return {
            "input_features": input_features,
            "labels": torch.tensor(labels, dtype=torch.long),
            "text": entry.text,
            "accent": entry.accent or "unknown",
            "audio_filepath": str(wav_path),
        }


@dataclass
class WhisperCollator:
    """Pads input_features and labels to the batch max length; replaces label padding with -100 for loss masking."""

    processor: WhisperProcessor

    def __call__(self, batch: List[dict]) -> dict:
        input_features = torch.stack([b["input_features"] for b in batch])

        label_lengths = [len(b["labels"]) for b in batch]
        max_label_len = max(label_lengths)
        pad_id = self.processor.tokenizer.pad_token_id

        labels = torch.full((len(batch), max_label_len), pad_id, dtype=torch.long)
        for i, b in enumerate(batch):
            labels[i, : len(b["labels"])] = b["labels"]
        labels[labels == pad_id] = -100

        return {
            "input_features": input_features,
            "labels": labels,
            "texts": [b["text"] for b in batch],
            "accents": [b["accent"] for b in batch],
            "audio_filepaths": [b["audio_filepath"] for b in batch],
        }

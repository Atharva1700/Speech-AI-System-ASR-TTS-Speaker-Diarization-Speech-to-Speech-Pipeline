"""
audio_events/data/dataset.py

Dataset loader for audio event classification. Supports two manifest styles:
  - ESC-50-style: CSV with columns [filename, category, fold] -> single-label
  - AudioSet-style: JSONL with {"audio_filepath": ..., "labels": ["Dog", "Bark"]} -> multi-label

Both are converted internally to a unified (waveform -> log-mel -> label) interface.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List, Optional

import torch
from torch.utils.data import Dataset

from common.utils.audio import AudioConfig, MelSpectrogramExtractor, load_audio


class ESC50Dataset(Dataset):
    """Single-label audio event dataset (ESC-50 convention: 50 classes, 5 folds for cross-validation)."""

    def __init__(
        self,
        csv_path: str | Path,
        audio_dir: str | Path,
        audio_cfg: AudioConfig = AudioConfig(sample_rate=44100, n_mels=128),
        folds: Optional[List[int]] = None,
        fixed_duration: float = 5.0,
    ):
        self.audio_dir = Path(audio_dir)
        self.mel_extractor = MelSpectrogramExtractor(audio_cfg)
        self.audio_cfg = audio_cfg
        self.fixed_duration = fixed_duration

        self.entries = []
        categories = set()
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fold = int(row.get("fold", 1))
                if folds is not None and fold not in folds:
                    continue
                self.entries.append({"filename": row["filename"], "category": row["category"], "fold": fold})
                categories.add(row["category"])

        self.classes = sorted(categories)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        wav_path = self.audio_dir / entry["filename"]
        waveform, sr = load_audio(wav_path, target_sr=self.audio_cfg.sample_rate)

        target_samples = int(self.fixed_duration * sr)
        if waveform.shape[-1] < target_samples:
            pad = target_samples - waveform.shape[-1]
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        else:
            waveform = waveform[:, :target_samples]

        mel = self.mel_extractor(waveform).squeeze(0)  # [n_mels, T]
        label = self.class_to_idx[entry["category"]]

        return {"mel": mel, "label": label, "filename": entry["filename"], "category": entry["category"]}


class AudioSetStyleDataset(Dataset):
    """Multi-label audio event dataset (AudioSet convention: clips can have multiple simultaneous tags)."""

    def __init__(
        self,
        manifest_path: str | Path,
        label_vocab: List[str],
        audio_cfg: AudioConfig = AudioConfig(sample_rate=16000, n_mels=128),
        fixed_duration: float = 10.0,
    ):
        self.label_vocab = label_vocab
        self.label_to_idx = {l: i for i, l in enumerate(label_vocab)}
        self.mel_extractor = MelSpectrogramExtractor(audio_cfg)
        self.audio_cfg = audio_cfg
        self.fixed_duration = fixed_duration

        self.entries = []
        with open(manifest_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.entries.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        entry = self.entries[idx]
        waveform, sr = load_audio(entry["audio_filepath"], target_sr=self.audio_cfg.sample_rate)

        target_samples = int(self.fixed_duration * sr)
        if waveform.shape[-1] < target_samples:
            pad = target_samples - waveform.shape[-1]
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        else:
            waveform = waveform[:, :target_samples]

        mel = self.mel_extractor(waveform).squeeze(0)

        label_vec = torch.zeros(len(self.label_vocab))
        for label in entry["labels"]:
            if label in self.label_to_idx:
                label_vec[self.label_to_idx[label]] = 1.0

        return {"mel": mel, "label": label_vec, "labels_text": entry["labels"], "audio_filepath": entry["audio_filepath"]}


def audio_event_collate_fn(batch: List[dict]) -> dict:
    min_frames = min(b["mel"].shape[-1] for b in batch)
    mels = torch.stack([b["mel"][:, :min_frames] for b in batch])

    if isinstance(batch[0]["label"], torch.Tensor):
        # Multi-label case: each label is already a fixed-length one-hot/multi-hot vector
        labels = torch.stack([b["label"] for b in batch])
    else:
        # Single-label case: each label is a plain int class index
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

    return {"mels": mels, "labels": labels}

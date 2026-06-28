"""
tts/data/dataset.py

LJSpeech-style dataset loader for Tacotron2 training. Expects a metadata
file in the LJSpeech convention:

    LJ001-0001|Printing, in the only sense with which we are at present concerned, differs...

i.e. `<clip_id>|<transcript>` (pipe-separated), with audio at
`<wavs_dir>/<clip_id>.wav`. This format is directly compatible with LJSpeech,
and trivially adaptable to VCTK / LibriTTS by writing a small conversion
script (kept format-agnostic on purpose so swapping corpora doesn't touch
training code).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from common.utils.audio import AudioConfig, MelSpectrogramExtractor, load_audio, rms_normalize
from tts.text_processing import TextFrontend


class LJSpeechStyleDataset(Dataset):
    def __init__(
        self,
        metadata_path: str | Path,
        wavs_dir: str | Path,
        text_frontend: TextFrontend,
        audio_cfg: AudioConfig = AudioConfig(),
        max_text_len: int = 250,
        max_mel_frames: int = 1000,
    ):
        self.wavs_dir = Path(wavs_dir)
        self.text_frontend = text_frontend
        self.mel_extractor = MelSpectrogramExtractor(audio_cfg)
        self.audio_cfg = audio_cfg
        self.max_text_len = max_text_len
        self.max_mel_frames = max_mel_frames

        self.entries: List[Tuple[str, str]] = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                clip_id, transcript = parts[0], parts[-1]  # tolerate LJSpeech's 3-column variant
                self.entries.append((clip_id, transcript))

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict:
        clip_id, transcript = self.entries[idx]
        wav_path = self.wavs_dir / f"{clip_id}.wav"
        waveform, sr = load_audio(wav_path, target_sr=self.audio_cfg.sample_rate)
        waveform = rms_normalize(waveform)

        mel = self.mel_extractor(waveform).squeeze(0)  # [n_mels, T]
        mel = mel[:, : self.max_mel_frames]

        text_ids = self.text_frontend.text_to_ids(transcript)[: self.max_text_len]

        stop_targets = torch.zeros(mel.shape[-1])
        stop_targets[-1] = 1.0  # last frame signals stop

        return {
            "text_ids": torch.tensor(text_ids, dtype=torch.long),
            "text_len": len(text_ids),
            "mel": mel,
            "mel_len": mel.shape[-1],
            "stop_targets": stop_targets,
            "transcript": transcript,
            "clip_id": clip_id,
        }


def tts_collate_fn(batch: List[dict]) -> dict:
    """Pads text and mel sequences to batch max length."""
    text_lens = torch.tensor([b["text_len"] for b in batch], dtype=torch.long)
    mel_lens = torch.tensor([b["mel_len"] for b in batch], dtype=torch.long)

    max_text_len = int(text_lens.max())
    max_mel_len = int(mel_lens.max())
    n_mels = batch[0]["mel"].shape[0]

    text_ids = torch.zeros(len(batch), max_text_len, dtype=torch.long)
    mels = torch.zeros(len(batch), n_mels, max_mel_len)
    stop_targets = torch.zeros(len(batch), max_mel_len)
    mel_mask = torch.ones(len(batch), max_mel_len, dtype=torch.bool)  # True = padding

    for i, b in enumerate(batch):
        text_ids[i, : b["text_len"]] = b["text_ids"]
        mels[i, :, : b["mel_len"]] = b["mel"]
        stop_targets[i, : b["mel_len"]] = b["stop_targets"]
        mel_mask[i, : b["mel_len"]] = False

    return {
        "text_ids": text_ids,
        "text_lens": text_lens,
        "mels": mels,
        "mel_lens": mel_lens,
        "stop_targets": stop_targets,
        "mel_mask": mel_mask,
        "transcripts": [b["transcript"] for b in batch],
        "clip_ids": [b["clip_id"] for b in batch],
    }

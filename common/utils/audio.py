"""
common/utils/audio.py

Shared audio I/O and feature-extraction utilities used across ASR, TTS,
diarization, speech2speech, and audio-event modules. Keeping this in one
place avoids five slightly-different mel-spectrogram implementations
producing subtly incompatible features.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T


@dataclasses.dataclass
class AudioConfig:
    sample_rate: int = 16000
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    f_min: float = 0.0
    f_max: Optional[float] = 8000.0
    power: float = 1.0
    normalize_mel: bool = True
    mel_floor_db: float = -100.0


def load_audio(path: str | Path, target_sr: int = 16000, mono: bool = True) -> Tuple[torch.Tensor, int]:
    """Load an audio file and resample to target_sr. Returns (waveform [1, T], sr)."""
    waveform, sr = torchaudio.load(str(path))
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != target_sr:
        resampler = T.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
        sr = target_sr
    return waveform, sr


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    """Save a [1, T] or [T] waveform tensor to disk."""
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(path), waveform.cpu(), sample_rate)


class MelSpectrogramExtractor:
    """
    Log-mel spectrogram extractor used by both the TTS acoustic model (as a
    training target) and the audio-event classifier (as an input feature).
    Centralizing this means the TTS vocoder and the CNN classifier are
    guaranteed to see mel features computed the same way.
    """

    def __init__(self, cfg: AudioConfig = AudioConfig()):
        self.cfg = cfg
        self.mel_transform = T.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            n_mels=cfg.n_mels,
            power=cfg.power,
        )
        self.amplitude_to_db = T.AmplitudeToDB(stype="power" if cfg.power == 2.0 else "magnitude")

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: [..., T] -> log-mel: [..., n_mels, frames]"""
        mel = self.mel_transform(waveform)
        log_mel = self.amplitude_to_db(mel)
        if self.cfg.normalize_mel:
            log_mel = torch.clamp(log_mel, min=self.cfg.mel_floor_db, max=0.0)
            log_mel = (log_mel - self.cfg.mel_floor_db) / (-self.cfg.mel_floor_db)  # -> [0, 1]
        return log_mel


def trim_silence(waveform: torch.Tensor, sr: int, top_db: float = 30.0) -> torch.Tensor:
    """Light-weight energy-based silence trim using torchaudio's vad-like approach via librosa fallback."""
    try:
        import librosa

        wav_np = waveform.squeeze(0).numpy()
        trimmed, _ = librosa.effects.trim(wav_np, top_db=top_db)
        return torch.from_numpy(trimmed).unsqueeze(0)
    except ImportError:
        return waveform


def chunk_waveform(waveform: torch.Tensor, sr: int, chunk_seconds: float = 30.0, overlap_seconds: float = 1.0):
    """Yield overlapping chunks of a long waveform — used for ASR streaming and diarization on long files."""
    chunk_samples = int(chunk_seconds * sr)
    overlap_samples = int(overlap_seconds * sr)
    step = chunk_samples - overlap_samples
    total = waveform.shape[-1]
    start = 0
    while start < total:
        end = min(start + chunk_samples, total)
        yield start / sr, end / sr, waveform[..., start:end]
        if end == total:
            break
        start += step


def rms_normalize(waveform: torch.Tensor, target_db: float = -20.0) -> torch.Tensor:
    """Normalize waveform RMS to a target dBFS — used before TTS vocoding and before diarization embedding."""
    rms = torch.sqrt(torch.mean(waveform**2) + 1e-9)
    target_rms = 10 ** (target_db / 20)
    gain = target_rms / (rms + 1e-9)
    return waveform * gain

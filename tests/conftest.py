"""
tests/conftest.py

Shared pytest fixtures: synthetic audio generation so the test suite never
needs real datasets or downloaded models for the unit/smoke tests. Where a
test genuinely needs a pretrained model (e.g. Whisper, pyannote), it's
marked and skipped if network/model access isn't available in the test
environment -- see pytest.ini for marker config.
"""
from __future__ import annotations

import math

import pytest
import torch


def make_sine_wave(duration_s: float = 2.0, sr: int = 16000, freq: float = 220.0) -> torch.Tensor:
    """Generates a synthetic sine-wave 'utterance' standing in for real speech audio in smoke tests."""
    t = torch.linspace(0, duration_s, int(duration_s * sr))
    waveform = 0.3 * torch.sin(2 * math.pi * freq * t)
    return waveform.unsqueeze(0)  # [1, T]


@pytest.fixture
def synthetic_waveform_16k():
    return make_sine_wave(duration_s=2.0, sr=16000), 16000


@pytest.fixture
def synthetic_waveform_22k():
    return make_sine_wave(duration_s=2.0, sr=22050), 22050


@pytest.fixture
def synthetic_waveform_44k():
    return make_sine_wave(duration_s=5.0, sr=44100), 44100


@pytest.fixture
def tmp_audio_file(tmp_path, synthetic_waveform_16k):
    import torchaudio

    waveform, sr = synthetic_waveform_16k
    path = tmp_path / "synthetic.wav"
    torchaudio.save(str(path), waveform, sr)
    return str(path)

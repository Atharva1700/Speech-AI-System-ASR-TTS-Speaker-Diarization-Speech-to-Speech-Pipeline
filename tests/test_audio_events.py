"""tests/test_audio_events.py — smoke tests for the audio event CNN, both single- and multi-label modes."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio_events.model import AudioCNNConfig, AudioEventCNN, audio_event_loss


def test_cnn_forward_pass_single_label_shape():
    cfg = AudioCNNConfig(n_mels=64, num_classes=10, multi_label=False, conv_channels=(16, 32, 64, 128))
    model = AudioEventCNN(cfg)

    batch_size, n_mels, n_frames = 4, 64, 100
    mel = torch.randn(batch_size, n_mels, n_frames)
    logits = model(mel)

    assert logits.shape == (batch_size, 10)


def test_cnn_forward_pass_multi_label_shape():
    cfg = AudioCNNConfig(n_mels=64, num_classes=5, multi_label=True, conv_channels=(16, 32, 64, 128))
    model = AudioEventCNN(cfg)

    mel = torch.randn(3, 64, 80)
    logits = model(mel)
    probs = model.predict_proba(mel)

    assert logits.shape == (3, 5)
    assert probs.shape == (3, 5)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_cnn_single_label_probs_sum_to_one():
    cfg = AudioCNNConfig(n_mels=64, num_classes=10, multi_label=False, conv_channels=(16, 32, 64, 128))
    model = AudioEventCNN(cfg)
    mel = torch.randn(2, 64, 90)
    probs = model.predict_proba(mel)
    sums = probs.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)


def test_loss_decreases_single_label():
    cfg = AudioCNNConfig(n_mels=32, num_classes=4, multi_label=False, conv_channels=(8, 16, 32, 64))
    model = AudioEventCNN(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    mel = torch.randn(8, 32, 50)
    labels = torch.randint(0, 4, (8,))

    losses = []
    for _ in range(15):
        logits = model(mel)
        loss = audio_event_loss(logits, labels, multi_label=False)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_loss_decreases_multi_label():
    cfg = AudioCNNConfig(n_mels=32, num_classes=6, multi_label=True, conv_channels=(8, 16, 32, 64))
    model = AudioEventCNN(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    mel = torch.randn(8, 32, 50)
    labels = torch.randint(0, 2, (8, 6)).float()

    losses = []
    for _ in range(15):
        logits = model(mel)
        loss = audio_event_loss(logits, labels, multi_label=True)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_cnn_handles_3d_and_4d_input():
    cfg = AudioCNNConfig(n_mels=32, num_classes=4, conv_channels=(8, 16, 32, 64))
    model = AudioEventCNN(cfg)

    mel_3d = torch.randn(2, 32, 40)
    mel_4d = mel_3d.unsqueeze(1)

    out_3d = model(mel_3d)
    out_4d = model(mel_4d)

    assert out_3d.shape == out_4d.shape == (2, 4)

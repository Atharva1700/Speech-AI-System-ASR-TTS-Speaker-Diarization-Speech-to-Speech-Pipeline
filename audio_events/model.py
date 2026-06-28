"""
audio_events/model.py

Spectrogram-based CNN for audio event classification (e.g. ESC-50-style
environmental sounds, AudioSet-style tagging). Architecture: a VGG-style
stack of conv blocks with batch norm and max pooling over the log-mel
spectrogram (treated as a single-channel "image"), global average pooling,
and a linear classification head. Supports both single-label (softmax,
e.g. ESC-50) and multi-label (sigmoid, e.g. AudioSet-style tagging) modes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AudioCNNConfig:
    n_mels: int = 128
    num_classes: int = 50          # 50 for ESC-50; set to your label count
    multi_label: bool = False      # False = single-label softmax (ESC-50-style); True = sigmoid multi-label (AudioSet-style)
    conv_channels: Tuple[int, ...] = (64, 128, 256, 512)
    dropout: float = 0.3


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return self.pool(x)


class AudioEventCNN(nn.Module):
    """
    Input: log-mel spectrogram [B, 1, n_mels, T_frames]
    Output: class logits [B, num_classes]
    """

    def __init__(self, cfg: AudioCNNConfig = AudioCNNConfig()):
        super().__init__()
        self.cfg = cfg
        in_ch = 1
        blocks = []
        for out_ch in cfg.conv_channels:
            blocks.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(cfg.dropout)
        self.classifier = nn.Sequential(
            nn.Linear(cfg.conv_channels[-1], 256),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(256, cfg.num_classes),
        )

    def forward(self, mel_spectrogram: torch.Tensor) -> torch.Tensor:
        x = mel_spectrogram
        if x.dim() == 3:
            x = x.unsqueeze(1)  # [B, n_mels, T] -> [B, 1, n_mels, T]

        for block in self.blocks:
            x = block(x)

        x = self.global_pool(x).flatten(1)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits

    def predict_proba(self, mel_spectrogram: torch.Tensor) -> torch.Tensor:
        logits = self.forward(mel_spectrogram)
        if self.cfg.multi_label:
            return torch.sigmoid(logits)
        return F.softmax(logits, dim=-1)


def audio_event_loss(logits: torch.Tensor, targets: torch.Tensor, multi_label: bool) -> torch.Tensor:
    if multi_label:
        return F.binary_cross_entropy_with_logits(logits, targets.float())
    return F.cross_entropy(logits, targets.long())

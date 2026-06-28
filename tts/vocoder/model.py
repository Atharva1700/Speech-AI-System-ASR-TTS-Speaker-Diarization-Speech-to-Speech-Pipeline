"""
tts/vocoder/model.py

A HiFi-GAN-style neural vocoder: transposed-conv upsampling generator with
multi-receptive-field residual blocks, trained adversarially against a
multi-period discriminator. This converts the mel-spectrograms produced by
the Tacotron2 acoustic model into raw waveforms — Tacotron2 alone only
predicts mel frames, so a vocoder backend is required for actual audio.

This is a from-scratch, smaller-than-paper-scale implementation (fewer
channels / fewer residual blocks than the original HiFi-GAN V1) so it trains
in reasonable time on a single GPU while keeping the same generator/
discriminator structure and loss formulation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm


@dataclass
class VocoderConfig:
    n_mels: int = 80
    upsample_rates: Tuple[int, ...] = (8, 8, 2, 2)        # product = hop_length (256)
    upsample_kernel_sizes: Tuple[int, ...] = (16, 16, 4, 4)
    upsample_initial_channel: int = 512
    resblock_kernel_sizes: Tuple[int, ...] = (3, 7, 11)
    resblock_dilation_sizes: Tuple[Tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    leaky_relu_slope: float = 0.1


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return (kernel_size * dilation - dilation) // 2


class ResBlock(nn.Module):
    """Multi-receptive-field-fusion residual block (HiFi-GAN's core building block)."""

    def __init__(self, channels: int, kernel_size: int, dilations: Tuple[int, ...], slope: float):
        super().__init__()
        self.slope = slope
        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=get_padding(kernel_size, d))
                )
                for d in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=get_padding(kernel_size, 1)))
                for _ in dilations
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, self.slope)
            xt = c1(xt)
            xt = F.leaky_relu(xt, self.slope)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for c in self.convs1:
            remove_weight_norm(c)
        for c in self.convs2:
            remove_weight_norm(c)


class Generator(nn.Module):
    """Mel-spectrogram -> waveform generator via transposed-conv upsampling + MRF residual blocks."""

    def __init__(self, cfg: VocoderConfig = VocoderConfig()):
        super().__init__()
        self.cfg = cfg
        self.num_upsamples = len(cfg.upsample_rates)
        self.num_kernels = len(cfg.resblock_kernel_sizes)

        self.conv_pre = weight_norm(nn.Conv1d(cfg.n_mels, cfg.upsample_initial_channel, 7, padding=3))

        self.ups = nn.ModuleList()
        ch = cfg.upsample_initial_channel
        for rate, kernel in zip(cfg.upsample_rates, cfg.upsample_kernel_sizes):
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(ch, ch // 2, kernel, stride=rate, padding=(kernel - rate) // 2)
                )
            )
            ch //= 2

        self.resblocks = nn.ModuleList()
        ch = cfg.upsample_initial_channel
        for _ in cfg.upsample_rates:
            ch //= 2
            for k, d in zip(cfg.resblock_kernel_sizes, cfg.resblock_dilation_sizes):
                self.resblocks.append(ResBlock(ch, k, d, cfg.leaky_relu_slope))

        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, padding=3))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: [B, n_mels, T] -> waveform: [B, 1, T * hop_length]"""
        x = self.conv_pre(mel)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.cfg.leaky_relu_slope)
            x = self.ups[i](x)
            res_sum = None
            for j in range(self.num_kernels):
                rb_out = self.resblocks[i * self.num_kernels + j](x)
                res_sum = rb_out if res_sum is None else res_sum + rb_out
            x = res_sum / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self):
        for up in self.ups:
            remove_weight_norm(up)
        for rb in self.resblocks:
            rb.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)


class PeriodDiscriminator(nn.Module):
    """One sub-discriminator of the Multi-Period Discriminator, reshaping the waveform by a fixed period."""

    def __init__(self, period: int, slope: float = 0.1):
        super().__init__()
        self.period = period
        self.slope = slope
        kernel, stride = 5, 3
        channels = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(channels[i], channels[i + 1], (kernel, 1), (stride, 1), padding=(get_padding(kernel, 1), 0))
                )
                for i in range(len(channels) - 1)
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            pad = self.period - (t % self.period)
            x = F.pad(x, (0, pad), mode="reflect")
            t += pad
        x = x.view(b, c, t // self.period, self.period)

        for conv in self.convs:
            x = F.leaky_relu(conv(x), self.slope)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: Tuple[int, ...] = (2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(self, x: torch.Tensor):
        outputs, fmaps = [], []
        for d in self.discriminators:
            out, fmap = d(x)
            outputs.append(out)
            fmaps.append(fmap)
        return outputs, fmaps


def discriminator_loss(real_outputs: List[torch.Tensor], fake_outputs: List[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for real, fake in zip(real_outputs, fake_outputs):
        loss += torch.mean((1 - real) ** 2) + torch.mean(fake**2)
    return loss


def generator_adv_loss(fake_outputs: List[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for fake in fake_outputs:
        loss += torch.mean((1 - fake) ** 2)
    return loss


def feature_matching_loss(real_fmaps: List[List[torch.Tensor]], fake_fmaps: List[List[torch.Tensor]]) -> torch.Tensor:
    loss = 0.0
    for rf, ff in zip(real_fmaps, fake_fmaps):
        for r, f in zip(rf, ff):
            loss += F.l1_loss(f, r.detach())
    return loss

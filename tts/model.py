"""
tts/model.py

Tacotron2-style sequence-to-sequence TTS acoustic model: a CBHG/conv-based
text encoder, a location-sensitive attention mechanism, and an autoregressive
LSTM decoder that predicts mel-spectrogram frames plus a stop-token, with a
5-layer convolutional postnet refining the output — this is the same overall
architecture as the original Tacotron2 paper (Shen et al., 2018), reimplemented
here from scratch rather than imported from a pretrained checkpoint.

Pipeline: text -> phoneme/char IDs -> encoder -> attention -> decoder -> mel
spectrogram -> (vocoder, separate module) -> waveform.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Tacotron2Config:
    vocab_size: int = 100          # size of character/phoneme symbol set
    embedding_dim: int = 512
    encoder_conv_layers: int = 3
    encoder_conv_kernel: int = 5
    encoder_lstm_hidden: int = 256  # bidirectional -> 512 total

    n_mels: int = 80
    decoder_prenet_dims: tuple = (256, 256)
    decoder_lstm_hidden: int = 1024
    attention_dim: int = 128
    attention_location_n_filters: int = 32
    attention_location_kernel_size: int = 31

    postnet_conv_layers: int = 5
    postnet_channels: int = 512
    postnet_kernel: int = 5

    max_decoder_steps: int = 1000
    stop_threshold: float = 0.5
    dropout: float = 0.5


class EncoderConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(F.relu(self.bn(self.conv(x))))


class TextEncoder(nn.Module):
    """Character embedding -> stack of conv blocks -> bidirectional LSTM."""

    def __init__(self, cfg: Tacotron2Config):
        super().__init__()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim)
        self.convs = nn.ModuleList(
            [
                EncoderConvBlock(cfg.embedding_dim, cfg.encoder_conv_kernel, cfg.dropout)
                for _ in range(cfg.encoder_conv_layers)
            ]
        )
        self.lstm = nn.LSTM(
            cfg.embedding_dim, cfg.encoder_lstm_hidden, batch_first=True, bidirectional=True
        )

    def forward(self, text_ids: torch.Tensor, text_lengths: torch.Tensor) -> torch.Tensor:
        x = self.embedding(text_ids).transpose(1, 2)  # [B, emb, T]
        for conv in self.convs:
            x = conv(x)
        x = x.transpose(1, 2)  # [B, T, emb]

        packed = nn.utils.rnn.pack_padded_sequence(x, text_lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, _ = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        return outputs  # [B, T, 2*hidden]


class LocationSensitiveAttention(nn.Module):
    """Hybrid content + location-based attention, as in Tacotron2 / Chorowski et al."""

    def __init__(self, cfg: Tacotron2Config, encoder_dim: int):
        super().__init__()
        self.query_layer = nn.Linear(cfg.decoder_lstm_hidden, cfg.attention_dim, bias=False)
        self.memory_layer = nn.Linear(encoder_dim, cfg.attention_dim, bias=False)
        self.location_conv = nn.Conv1d(
            2, cfg.attention_location_n_filters,
            kernel_size=cfg.attention_location_kernel_size,
            padding=(cfg.attention_location_kernel_size - 1) // 2,
            bias=False,
        )
        self.location_dense = nn.Linear(cfg.attention_location_n_filters, cfg.attention_dim, bias=False)
        self.v = nn.Linear(cfg.attention_dim, 1, bias=False)

    def forward(
        self,
        query: torch.Tensor,           # [B, decoder_hidden]
        memory: torch.Tensor,          # [B, T_enc, encoder_dim]
        memory_proj: torch.Tensor,     # [B, T_enc, attn_dim] -- precomputed
        attn_weights_cat: torch.Tensor,  # [B, 2, T_enc] (prev + cumulative)
        mask: Optional[torch.Tensor] = None,
    ):
        processed_query = self.query_layer(query).unsqueeze(1)  # [B, 1, attn_dim]
        processed_loc = self.location_dense(self.location_conv(attn_weights_cat).transpose(1, 2))
        energies = self.v(torch.tanh(processed_query + processed_loc + memory_proj)).squeeze(-1)  # [B, T_enc]

        if mask is not None:
            energies = energies.masked_fill(mask, -1e4)

        attn_weights = F.softmax(energies, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), memory).squeeze(1)  # [B, encoder_dim]
        return context, attn_weights


class Prenet(nn.Module):
    def __init__(self, in_dim: int, sizes: tuple, dropout: float):
        super().__init__()
        layers = []
        prev = in_dim
        for size in sizes:
            layers.append(nn.Linear(prev, size))
            prev = size
        self.layers = nn.ModuleList(layers)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            # dropout is applied even at inference time in original Tacotron2 -- adds useful stochasticity
            x = F.dropout(F.relu(layer(x)), p=self.dropout, training=True)
        return x


class Postnet(nn.Module):
    """5-layer conv stack refining the predicted mel before final output (residual correction)."""

    def __init__(self, cfg: Tacotron2Config):
        super().__init__()
        convs = []
        in_ch = cfg.n_mels
        for i in range(cfg.postnet_conv_layers):
            out_ch = cfg.postnet_channels if i < cfg.postnet_conv_layers - 1 else cfg.n_mels
            convs.append(
                nn.Sequential(
                    nn.Conv1d(in_ch, out_ch, cfg.postnet_kernel, padding=cfg.postnet_kernel // 2),
                    nn.BatchNorm1d(out_ch),
                )
            )
            in_ch = out_ch
        self.convs = nn.ModuleList(convs)
        self.dropout = nn.Dropout(0.5)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < len(self.convs) - 1:
                x = torch.tanh(x)
            x = self.dropout(x)
        return x


class Decoder(nn.Module):
    """Autoregressive LSTM decoder predicting one mel frame (+ stop token) per step."""

    def __init__(self, cfg: Tacotron2Config, encoder_dim: int):
        super().__init__()
        self.cfg = cfg
        self.encoder_dim = encoder_dim
        self.prenet = Prenet(cfg.n_mels, cfg.decoder_prenet_dims, cfg.dropout)

        self.attention_rnn = nn.LSTMCell(cfg.decoder_prenet_dims[-1] + encoder_dim, cfg.decoder_lstm_hidden)
        self.attention = LocationSensitiveAttention(cfg, encoder_dim)
        self.decoder_rnn = nn.LSTMCell(cfg.decoder_lstm_hidden + encoder_dim, cfg.decoder_lstm_hidden)

        self.mel_proj = nn.Linear(cfg.decoder_lstm_hidden + encoder_dim, cfg.n_mels)
        self.stop_proj = nn.Linear(cfg.decoder_lstm_hidden + encoder_dim, 1)
        self.memory_layer = nn.Linear(encoder_dim, cfg.attention_dim, bias=False)

    def _init_states(self, memory: torch.Tensor):
        B, T_enc, _ = memory.shape
        device = memory.device
        h_attn = torch.zeros(B, self.cfg.decoder_lstm_hidden, device=device)
        c_attn = torch.zeros(B, self.cfg.decoder_lstm_hidden, device=device)
        h_dec = torch.zeros(B, self.cfg.decoder_lstm_hidden, device=device)
        c_dec = torch.zeros(B, self.cfg.decoder_lstm_hidden, device=device)
        context = torch.zeros(B, self.encoder_dim, device=device)
        attn_weights = torch.zeros(B, T_enc, device=device)
        attn_weights_cum = torch.zeros(B, T_enc, device=device)
        return h_attn, c_attn, h_dec, c_dec, context, attn_weights, attn_weights_cum

    def forward(self, memory: torch.Tensor, mel_targets: torch.Tensor, memory_mask: Optional[torch.Tensor] = None):
        """Teacher-forced forward pass for training. mel_targets: [B, n_mels, T_dec]"""
        B, T_enc, _ = memory.shape
        T_dec = mel_targets.shape[-1]
        memory_proj = self.memory_layer(memory)

        h_attn, c_attn, h_dec, c_dec, context, attn_weights, attn_weights_cum = self._init_states(memory)

        go_frame = torch.zeros(B, self.cfg.n_mels, device=memory.device)
        prev_mel = go_frame

        mel_outputs, stop_outputs, alignments = [], [], []

        for t in range(T_dec):
            prenet_out = self.prenet(prev_mel)
            attn_rnn_input = torch.cat([prenet_out, context], dim=-1)
            h_attn, c_attn = self.attention_rnn(attn_rnn_input, (h_attn, c_attn))

            attn_cat = torch.stack([attn_weights, attn_weights_cum], dim=1)  # [B, 2, T_enc]
            context, attn_weights = self.attention(h_attn, memory, memory_proj, attn_cat, memory_mask)
            attn_weights_cum = attn_weights_cum + attn_weights

            decoder_input = torch.cat([h_attn, context], dim=-1)
            h_dec, c_dec = self.decoder_rnn(decoder_input, (h_dec, c_dec))

            proj_input = torch.cat([h_dec, context], dim=-1)
            mel_out = self.mel_proj(proj_input)
            stop_out = self.stop_proj(proj_input)

            mel_outputs.append(mel_out)
            stop_outputs.append(stop_out)
            alignments.append(attn_weights)

            prev_mel = mel_targets[:, :, t]  # teacher forcing

        mel_outputs = torch.stack(mel_outputs, dim=-1)       # [B, n_mels, T_dec]
        stop_outputs = torch.cat(stop_outputs, dim=-1)       # [B, T_dec]
        alignments = torch.stack(alignments, dim=1)          # [B, T_dec, T_enc]
        return mel_outputs, stop_outputs, alignments

    @torch.no_grad()
    def inference(self, memory: torch.Tensor, memory_mask: Optional[torch.Tensor] = None):
        """Autoregressive generation (no teacher forcing) until stop token fires or max steps reached."""
        B, T_enc, _ = memory.shape
        memory_proj = self.memory_layer(memory)
        h_attn, c_attn, h_dec, c_dec, context, attn_weights, attn_weights_cum = self._init_states(memory)

        prev_mel = torch.zeros(B, self.cfg.n_mels, device=memory.device)
        mel_outputs, alignments = [], []
        finished = torch.zeros(B, dtype=torch.bool, device=memory.device)

        for _ in range(self.cfg.max_decoder_steps):
            prenet_out = self.prenet(prev_mel)
            attn_rnn_input = torch.cat([prenet_out, context], dim=-1)
            h_attn, c_attn = self.attention_rnn(attn_rnn_input, (h_attn, c_attn))

            attn_cat = torch.stack([attn_weights, attn_weights_cum], dim=1)
            context, attn_weights = self.attention(h_attn, memory, memory_proj, attn_cat, memory_mask)
            attn_weights_cum = attn_weights_cum + attn_weights

            decoder_input = torch.cat([h_attn, context], dim=-1)
            h_dec, c_dec = self.decoder_rnn(decoder_input, (h_dec, c_dec))

            proj_input = torch.cat([h_dec, context], dim=-1)
            mel_out = self.mel_proj(proj_input)
            stop_logit = self.stop_proj(proj_input)

            mel_outputs.append(mel_out)
            alignments.append(attn_weights)
            prev_mel = mel_out

            finished = finished | (torch.sigmoid(stop_logit).squeeze(-1) > self.cfg.stop_threshold)
            if finished.all():
                break

        mel_outputs = torch.stack(mel_outputs, dim=-1)
        alignments = torch.stack(alignments, dim=1)
        return mel_outputs, alignments


class Tacotron2(nn.Module):
    def __init__(self, cfg: Tacotron2Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = TextEncoder(cfg)
        encoder_dim = cfg.encoder_lstm_hidden * 2
        self.decoder = Decoder(cfg, encoder_dim)
        self.postnet = Postnet(cfg)

    @staticmethod
    def get_mask_from_lengths(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
        """Returns a [B, max_len] boolean mask where True = padding position."""
        max_len = max_len or int(lengths.max().item())
        ids = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        mask = ids >= lengths.unsqueeze(1)
        return mask

    def forward(self, text_ids: torch.Tensor, text_lengths: torch.Tensor, mel_targets: torch.Tensor):
        memory = self.encoder(text_ids, text_lengths)
        memory_mask = self.get_mask_from_lengths(text_lengths, max_len=memory.shape[1])
        mel_outputs, stop_outputs, alignments = self.decoder(memory, mel_targets, memory_mask)
        mel_outputs_postnet = mel_outputs + self.postnet(mel_outputs)
        return mel_outputs, mel_outputs_postnet, stop_outputs, alignments

    @torch.no_grad()
    def infer(self, text_ids: torch.Tensor, text_lengths: torch.Tensor):
        memory = self.encoder(text_ids, text_lengths)
        memory_mask = self.get_mask_from_lengths(text_lengths, max_len=memory.shape[1])
        mel_outputs, alignments = self.decoder.inference(memory, memory_mask)
        mel_outputs_postnet = mel_outputs + self.postnet(mel_outputs)
        return mel_outputs_postnet, alignments


def tacotron2_loss(
    mel_outputs: torch.Tensor,
    mel_outputs_postnet: torch.Tensor,
    stop_outputs: torch.Tensor,
    mel_targets: torch.Tensor,
    stop_targets: torch.Tensor,
    mel_mask: Optional[torch.Tensor] = None,
):
    """
    Standard Tacotron2 loss: MSE on pre- and post-net mel predictions + BCE on stop-token,
    masked to ignore padded decoder timesteps.
    """
    if mel_mask is not None:
        mel_mask_exp = mel_mask.unsqueeze(1).expand_as(mel_targets)  # [B, n_mels, T]
        mel_loss_pre = F.mse_loss(mel_outputs * ~mel_mask_exp, mel_targets * ~mel_mask_exp)
        mel_loss_post = F.mse_loss(mel_outputs_postnet * ~mel_mask_exp, mel_targets * ~mel_mask_exp)
        stop_loss = F.binary_cross_entropy_with_logits(
            stop_outputs * ~mel_mask, stop_targets * ~mel_mask
        )
    else:
        mel_loss_pre = F.mse_loss(mel_outputs, mel_targets)
        mel_loss_post = F.mse_loss(mel_outputs_postnet, mel_targets)
        stop_loss = F.binary_cross_entropy_with_logits(stop_outputs, stop_targets)

    total = mel_loss_pre + mel_loss_post + stop_loss
    return total, {"mel_loss_pre": mel_loss_pre.item(), "mel_loss_post": mel_loss_post.item(), "stop_loss": stop_loss.item()}

"""tests/test_tts.py — smoke tests for the Tacotron2 model, vocoder, and text frontend."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tts.model import Tacotron2, Tacotron2Config, tacotron2_loss
from tts.text_processing import TextFrontend
from tts.vocoder.model import Generator, MultiPeriodDiscriminator, VocoderConfig, discriminator_loss, generator_adv_loss


def test_text_frontend_char_level_round_trip():
    frontend = TextFrontend(use_phonemes=False)
    text = "Hello world!"
    ids = frontend.text_to_ids(text)
    assert len(ids) == len(text) + 1  # +1 for EOS token
    decoded = frontend.ids_to_text(ids)
    assert decoded == text


def test_text_frontend_vocab_size_positive():
    frontend = TextFrontend(use_phonemes=False)
    assert frontend.vocab_size() > 0


def test_tacotron2_forward_pass_shapes():
    cfg = Tacotron2Config(vocab_size=50, n_mels=80, embedding_dim=64, encoder_lstm_hidden=32, decoder_lstm_hidden=64, attention_dim=32)
    model = Tacotron2(cfg)

    batch_size, text_len, mel_len = 2, 10, 20
    text_ids = torch.randint(2, cfg.vocab_size, (batch_size, text_len))
    text_lengths = torch.tensor([text_len, text_len - 2])
    mel_targets = torch.randn(batch_size, cfg.n_mels, mel_len)

    mel_out, mel_out_post, stop_out, alignments = model(text_ids, text_lengths, mel_targets)

    assert mel_out.shape == (batch_size, cfg.n_mels, mel_len)
    assert mel_out_post.shape == (batch_size, cfg.n_mels, mel_len)
    assert stop_out.shape == (batch_size, mel_len)
    assert alignments.shape[0] == batch_size
    assert alignments.shape[1] == mel_len


def test_tacotron2_loss_is_finite_and_decreases():
    cfg = Tacotron2Config(vocab_size=50, n_mels=80, embedding_dim=64, encoder_lstm_hidden=32, decoder_lstm_hidden=64, attention_dim=32)
    model = Tacotron2(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    batch_size, text_len, mel_len = 2, 10, 20
    text_ids = torch.randint(2, cfg.vocab_size, (batch_size, text_len))
    text_lengths = torch.tensor([text_len, text_len])
    mel_targets = torch.randn(batch_size, cfg.n_mels, mel_len)
    stop_targets = torch.zeros(batch_size, mel_len)
    stop_targets[:, -1] = 1.0

    losses = []
    for _ in range(5):
        mel_out, mel_out_post, stop_out, _ = model(text_ids, text_lengths, mel_targets)
        loss, _ = tacotron2_loss(mel_out, mel_out_post, stop_out, mel_targets, stop_targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]  # loss should decrease when overfitting a tiny fixed batch


def test_tacotron2_inference_produces_mel():
    cfg = Tacotron2Config(
        vocab_size=50, n_mels=80, embedding_dim=64, encoder_lstm_hidden=32, decoder_lstm_hidden=64,
        attention_dim=32, max_decoder_steps=50,
    )
    model = Tacotron2(cfg)
    model.eval()

    text_ids = torch.randint(2, cfg.vocab_size, (1, 8))
    text_lengths = torch.tensor([8])

    mel_out, alignments = model.infer(text_ids, text_lengths)
    assert mel_out.shape[0] == 1
    assert mel_out.shape[1] == cfg.n_mels
    assert mel_out.shape[2] <= cfg.max_decoder_steps


def test_vocoder_generator_upsamples_correctly():
    cfg = VocoderConfig(n_mels=80, upsample_rates=(8, 8, 2, 2), upsample_kernel_sizes=(16, 16, 4, 4))
    generator = Generator(cfg)

    batch_size, mel_frames = 2, 32
    mel = torch.randn(batch_size, cfg.n_mels, mel_frames)
    waveform = generator(mel)

    expected_hop = 8 * 8 * 2 * 2  # 256
    assert waveform.shape[0] == batch_size
    assert waveform.shape[1] == 1
    # Allow some tolerance for kernel/padding rounding
    assert abs(waveform.shape[-1] - mel_frames * expected_hop) < expected_hop * 2
    assert torch.isfinite(waveform).all()
    assert waveform.abs().max() <= 1.0  # tanh-bounded output


def test_vocoder_discriminator_forward():
    discriminator = MultiPeriodDiscriminator(periods=(2, 3))
    waveform = torch.randn(2, 1, 8192)
    outputs, fmaps = discriminator(waveform)
    assert len(outputs) == 2
    assert len(fmaps) == 2


def test_vocoder_adversarial_losses_finite():
    discriminator = MultiPeriodDiscriminator(periods=(2, 3))
    real_wav = torch.randn(2, 1, 8192)
    fake_wav = torch.randn(2, 1, 8192)

    real_outs, _ = discriminator(real_wav)
    fake_outs, _ = discriminator(fake_wav)

    d_loss = discriminator_loss(real_outs, fake_outs)
    g_loss = generator_adv_loss(fake_outs)

    assert torch.isfinite(d_loss)
    assert torch.isfinite(g_loss)


def test_end_to_end_text_to_waveform_shapes():
    """Full chain smoke test: text -> Tacotron2 -> mel -> vocoder -> waveform."""
    frontend = TextFrontend(use_phonemes=False)
    tac_cfg = Tacotron2Config(
        vocab_size=frontend.vocab_size(), n_mels=80, embedding_dim=64, encoder_lstm_hidden=32,
        decoder_lstm_hidden=64, attention_dim=32, max_decoder_steps=30,
    )
    tacotron2 = Tacotron2(tac_cfg)
    tacotron2.eval()

    voc_cfg = VocoderConfig(n_mels=80)
    vocoder = Generator(voc_cfg)
    vocoder.eval()

    text_ids = torch.tensor([frontend.text_to_ids("hi there")])
    text_lengths = torch.tensor([text_ids.shape[1]])

    with torch.no_grad():
        mel_postnet, _ = tacotron2.infer(text_ids, text_lengths)
        waveform = vocoder(mel_postnet)

    assert waveform.dim() == 3
    assert waveform.shape[0] == 1
    assert torch.isfinite(waveform).all()

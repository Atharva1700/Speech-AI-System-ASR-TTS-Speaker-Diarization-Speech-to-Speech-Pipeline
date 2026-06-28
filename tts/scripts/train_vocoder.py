"""
tts/scripts/train_vocoder.py

Adversarial training of the HiFi-GAN-style vocoder: generator predicts
waveform from ground-truth mel-spectrogram, multi-period discriminator
tries to distinguish real vs. generated waveform, generator additionally
optimizes an L1 mel-reconstruction loss (recompute mel from generated audio,
compare to input mel) and a feature-matching loss against discriminator
activations -- this three-term generator loss is standard HiFi-GAN practice.

Usage:
    python tts/scripts/train_vocoder.py --config tts/configs/vocoder.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.utils.audio import AudioConfig, MelSpectrogramExtractor, load_audio, rms_normalize
from common.utils.training import AverageMeter, ExperimentLogger, load_yaml_config, save_checkpoint, set_seed
from tts.vocoder.model import (
    Generator,
    MultiPeriodDiscriminator,
    VocoderConfig,
    discriminator_loss,
    feature_matching_loss,
    generator_adv_loss,
)


class VocoderDataset(Dataset):
    """Loads (mel, waveform) pairs from random fixed-length audio segments for vocoder training."""

    def __init__(self, metadata_path: str, wavs_dir: str, audio_cfg: AudioConfig, segment_length: int = 8192):
        self.wavs_dir = Path(wavs_dir)
        self.audio_cfg = audio_cfg
        self.segment_length = segment_length
        self.mel_extractor = MelSpectrogramExtractor(audio_cfg)

        self.clip_ids = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.clip_ids.append(line.split("|")[0])

    def __len__(self):
        return len(self.clip_ids)

    def __getitem__(self, idx):
        clip_id = self.clip_ids[idx]
        wav_path = self.wavs_dir / f"{clip_id}.wav"
        waveform, sr = load_audio(wav_path, target_sr=self.audio_cfg.sample_rate)
        waveform = rms_normalize(waveform).squeeze(0)

        if waveform.shape[-1] >= self.segment_length:
            max_start = waveform.shape[-1] - self.segment_length
            start = torch.randint(0, max_start + 1, (1,)).item()
            waveform = waveform[start : start + self.segment_length]
        else:
            pad = self.segment_length - waveform.shape[-1]
            waveform = F.pad(waveform, (0, pad))

        mel = self.mel_extractor(waveform.unsqueeze(0)).squeeze(0)
        return {"waveform": waveform, "mel": mel}


def vocoder_collate_fn(batch):
    waveforms = torch.stack([b["waveform"] for b in batch])
    min_mel_len = min(b["mel"].shape[-1] for b in batch)
    mels = torch.stack([b["mel"][:, :min_mel_len] for b in batch])
    return {"waveforms": waveforms, "mels": mels}


def train(cfg: dict):
    set_seed(cfg["training"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    audio_cfg = AudioConfig(
        sample_rate=cfg["audio"]["sample_rate"], n_fft=cfg["audio"]["n_fft"], win_length=cfg["audio"]["win_length"],
        hop_length=cfg["audio"]["hop_length"], n_mels=cfg["audio"]["n_mels"], f_min=cfg["audio"]["f_min"],
        f_max=cfg["audio"]["f_max"],
    )
    vocoder_cfg = VocoderConfig(n_mels=audio_cfg.n_mels)

    generator = Generator(vocoder_cfg).to(device)
    discriminator = MultiPeriodDiscriminator().to(device)
    mel_extractor = MelSpectrogramExtractor(audio_cfg).to(device) if hasattr(MelSpectrogramExtractor, "to") else MelSpectrogramExtractor(audio_cfg)

    train_ds = VocoderDataset(
        cfg["data"]["train_metadata"], cfg["data"]["wavs_dir"], audio_cfg, segment_length=cfg["data"]["segment_length"]
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, collate_fn=vocoder_collate_fn, num_workers=2
    )

    opt_g = torch.optim.AdamW(generator.parameters(), lr=cfg["training"]["learning_rate"], betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=cfg["training"]["learning_rate"], betas=(0.8, 0.99))

    logger = ExperimentLogger(
        cfg["logging"]["log_dir"], cfg["logging"]["run_name"], use_wandb=cfg["logging"]["use_wandb"], config=cfg
    )

    global_step = 0
    g_loss_meter, d_loss_meter = AverageMeter(), AverageMeter()

    for epoch in range(cfg["training"]["num_epochs"]):
        for batch in train_loader:
            real_wav = batch["waveforms"].unsqueeze(1).to(device)  # [B, 1, T]
            mel = batch["mels"].to(device)

            fake_wav = generator(mel)
            min_len = min(real_wav.shape[-1], fake_wav.shape[-1])
            real_wav = real_wav[..., :min_len]
            fake_wav = fake_wav[..., :min_len]

            # --- Discriminator step ---
            real_outs, _ = discriminator(real_wav)
            fake_outs, _ = discriminator(fake_wav.detach())
            d_loss = discriminator_loss(real_outs, fake_outs)

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # --- Generator step ---
            real_outs, real_fmaps = discriminator(real_wav)
            fake_outs, fake_fmaps = discriminator(fake_wav)

            adv_loss = generator_adv_loss(fake_outs)
            fm_loss = feature_matching_loss(real_fmaps, fake_fmaps)

            fake_mel = mel_extractor(fake_wav.squeeze(1).cpu()).to(device) if device == "cpu" else mel_extractor(fake_wav.squeeze(1))
            min_mel_len = min(fake_mel.shape[-1], mel.shape[-1])
            mel_loss = F.l1_loss(fake_mel[..., :min_mel_len], mel[..., :min_mel_len])

            g_loss = adv_loss + cfg["training"]["fm_loss_weight"] * fm_loss + cfg["training"]["mel_loss_weight"] * mel_loss

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            g_loss_meter.update(g_loss.item())
            d_loss_meter.update(d_loss.item())
            global_step += 1

            if global_step % cfg["training"]["logging_every_n_steps"] == 0:
                logger.log_scalar("train/g_loss", g_loss_meter.avg, global_step)
                logger.log_scalar("train/d_loss", d_loss_meter.avg, global_step)
                logger.log_scalar("train/mel_loss", mel_loss.item(), global_step)
                print(f"epoch {epoch} step {global_step} g_loss {g_loss_meter.avg:.4f} d_loss {d_loss_meter.avg:.4f}")
                g_loss_meter.reset()
                d_loss_meter.reset()

            if global_step % cfg["training"]["save_every_n_steps"] == 0:
                save_checkpoint(
                    Path(cfg["training"]["output_dir"]) / f"generator_step{global_step}.pt", generator, opt_g, step=global_step, epoch=epoch
                )
                save_checkpoint(
                    Path(cfg["training"]["output_dir"]) / f"discriminator_step{global_step}.pt", discriminator, opt_d, step=global_step, epoch=epoch
                )

    save_checkpoint(Path(cfg["training"]["output_dir"]) / "generator_final.pt", generator, opt_g, step=global_step)
    logger.close()
    print("Vocoder training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    train(cfg)

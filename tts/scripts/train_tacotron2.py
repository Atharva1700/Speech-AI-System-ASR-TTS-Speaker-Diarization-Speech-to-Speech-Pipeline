"""
tts/scripts/train_tacotron2.py

Trains the Tacotron2-style acoustic model (text -> mel-spectrogram) with
teacher forcing. Train the vocoder (tts/scripts/train_vocoder.py) separately
-- standard practice, since vocoders are usually trained on ground-truth mels
(or ground-truth + a small amount of predicted-mel fine-tuning) rather than
jointly with the acoustic model.

Usage:
    python tts/scripts/train_tacotron2.py --config tts/configs/tacotron2.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.utils.audio import AudioConfig
from common.utils.training import AverageMeter, ExperimentLogger, load_yaml_config, save_checkpoint, set_seed
from tts.data.dataset import LJSpeechStyleDataset, tts_collate_fn
from tts.model import Tacotron2, Tacotron2Config, tacotron2_loss
from tts.text_processing import TextFrontend


def build_audio_config(cfg: dict) -> AudioConfig:
    a = cfg["audio"]
    return AudioConfig(
        sample_rate=a["sample_rate"], n_fft=a["n_fft"], win_length=a["win_length"],
        hop_length=a["hop_length"], n_mels=a["n_mels"], f_min=a["f_min"], f_max=a["f_max"],
    )


def train(cfg: dict):
    set_seed(cfg["training"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text_frontend = TextFrontend(use_phonemes=cfg["model"].get("use_phonemes", False))
    audio_cfg = build_audio_config(cfg)

    model_cfg = Tacotron2Config(
        vocab_size=text_frontend.vocab_size(),
        n_mels=audio_cfg.n_mels,
        embedding_dim=cfg["model"]["embedding_dim"],
        encoder_lstm_hidden=cfg["model"]["encoder_lstm_hidden"],
        decoder_lstm_hidden=cfg["model"]["decoder_lstm_hidden"],
        attention_dim=cfg["model"]["attention_dim"],
        max_decoder_steps=cfg["model"]["max_decoder_steps"],
        dropout=cfg["model"]["dropout"],
    )
    model = Tacotron2(model_cfg).to(device)

    train_ds = LJSpeechStyleDataset(
        cfg["data"]["train_metadata"], cfg["data"]["wavs_dir"], text_frontend, audio_cfg,
        max_text_len=cfg["data"]["max_text_len"], max_mel_frames=cfg["data"]["max_mel_frames"],
    )
    val_ds = LJSpeechStyleDataset(
        cfg["data"]["val_metadata"], cfg["data"]["wavs_dir"], text_frontend, audio_cfg,
        max_text_len=cfg["data"]["max_text_len"], max_mel_frames=cfg["data"]["max_mel_frames"],
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, collate_fn=tts_collate_fn, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=tts_collate_fn, num_workers=2
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=cfg["training"]["weight_decay"]
    )

    logger = ExperimentLogger(
        cfg["logging"]["log_dir"], cfg["logging"]["run_name"], use_wandb=cfg["logging"]["use_wandb"], config=cfg
    )

    global_step = 0
    best_val_loss = float("inf")
    loss_meter = AverageMeter()

    for epoch in range(cfg["training"]["num_epochs"]):
        model.train()
        for batch in train_loader:
            text_ids = batch["text_ids"].to(device)
            text_lens = batch["text_lens"].to(device)
            mels = batch["mels"].to(device)
            stop_targets = batch["stop_targets"].to(device)
            mel_mask = batch["mel_mask"].to(device)

            mel_out, mel_out_post, stop_out, alignments = model(text_ids, text_lens, mels)
            loss, loss_components = tacotron2_loss(mel_out, mel_out_post, stop_out, mels, stop_targets, mel_mask)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["max_grad_norm"])
            optimizer.step()

            loss_meter.update(loss.item())
            global_step += 1

            if global_step % cfg["training"]["logging_every_n_steps"] == 0:
                logger.log_scalar("train/loss", loss_meter.avg, global_step)
                logger.log_dict({f"train/{k}": v for k, v in loss_components.items()}, global_step)
                print(f"epoch {epoch} step {global_step} loss {loss_meter.avg:.4f}")
                loss_meter.reset()

            if global_step % cfg["training"]["eval_every_n_steps"] == 0:
                val_loss = evaluate(model, val_loader, device)
                logger.log_scalar("val/loss", val_loss, global_step)
                print(f"  [eval] step {global_step} val loss {val_loss:.4f}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        Path(cfg["training"]["output_dir"]) / "best_model.pt",
                        model, optimizer, step=global_step, epoch=epoch, extra={"val_loss": best_val_loss},
                    )

            if global_step % cfg["training"]["save_every_n_steps"] == 0:
                save_checkpoint(
                    Path(cfg["training"]["output_dir"]) / f"checkpoint_step{global_step}.pt",
                    model, optimizer, step=global_step, epoch=epoch,
                )

    logger.close()
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")
    return best_val_loss


@torch.no_grad()
def evaluate(model, dataloader, device) -> float:
    model.eval()
    meter = AverageMeter()
    for batch in dataloader:
        text_ids = batch["text_ids"].to(device)
        text_lens = batch["text_lens"].to(device)
        mels = batch["mels"].to(device)
        stop_targets = batch["stop_targets"].to(device)
        mel_mask = batch["mel_mask"].to(device)

        mel_out, mel_out_post, stop_out, _ = model(text_ids, text_lens, mels)
        loss, _ = tacotron2_loss(mel_out, mel_out_post, stop_out, mels, stop_targets, mel_mask)
        meter.update(loss.item())
    model.train()
    return meter.avg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    train(cfg)

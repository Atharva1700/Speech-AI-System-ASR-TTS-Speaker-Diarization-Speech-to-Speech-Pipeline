"""
asr/scripts/train_whisper.py

Fine-tunes Whisper on a domain-specific / accented speech manifest, optionally
with LoRA adapters (recommended for datasets under ~100h to avoid catastrophic
forgetting of Whisper's general ASR ability).

Usage:
    python asr/scripts/train_whisper.py --config asr/configs/finetune_whisper.yaml

This is real training code: it computes an actual cross-entropy loss over
Whisper's decoder, backprops, steps the optimizer, and periodically evaluates
WER on a held-out manifest. On a single consumer GPU with whisper-small and
LoRA, ~10-20h of accented audio fine-tunes in a few hours.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    get_linear_schedule_with_warmup,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from asr.data.dataset import AccentedSpeechDataset, WhisperCollator
from common.metrics.wer import compute_wer
from common.utils.training import AverageMeter, ExperimentLogger, load_yaml_config, save_checkpoint, set_seed


def build_model(cfg: dict):
    processor = WhisperProcessor.from_pretrained(cfg["model"]["base_model"])
    model = WhisperForConditionalGeneration.from_pretrained(cfg["model"]["base_model"])
    model.generation_config.language = cfg["model"]["language"]
    model.generation_config.task = cfg["model"]["task"]
    model.generation_config.forced_decoder_ids = None

    if cfg["model"].get("use_lora", False):
        from peft import LoraConfig, get_peft_model

        lora_cfg = cfg["model"]["lora"]
        peft_config = LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    return model, processor


@torch.no_grad()
def evaluate(model, processor, dataloader, device, num_beams: int = 5):
    model.eval()
    references, hypotheses = [], []
    for batch in dataloader:
        input_features = batch["input_features"].to(device)
        generated_ids = model.generate(
            input_features,
            num_beams=num_beams,
            max_new_tokens=225,
        )
        decoded = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        hypotheses.extend(decoded)
        references.extend(batch["texts"])
    model.train()
    result = compute_wer(references, hypotheses)
    return result, references, hypotheses


def train(cfg: dict):
    set_seed(cfg["training"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, processor = build_model(cfg)
    model.to(device)

    train_ds = AccentedSpeechDataset(
        cfg["data"]["train_manifest"],
        processor,
        audio_root=cfg["data"]["audio_root"],
        max_duration=cfg["data"]["max_duration"],
        min_duration=cfg["data"]["min_duration"],
        language=cfg["model"]["language"],
        task=cfg["model"]["task"],
    )
    val_ds = AccentedSpeechDataset(
        cfg["data"]["val_manifest"],
        processor,
        audio_root=cfg["data"]["audio_root"],
        language=cfg["model"]["language"],
        task=cfg["model"]["task"],
    )

    collator = WhisperCollator(processor)
    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, collate_fn=collator, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["eval_batch_size"], shuffle=False, collate_fn=collator, num_workers=2
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=cfg["training"]["weight_decay"]
    )
    total_steps = (len(train_loader) // cfg["training"]["grad_accumulation_steps"]) * cfg["training"]["num_epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=cfg["training"]["warmup_steps"], num_training_steps=total_steps
    )

    logger = ExperimentLogger(
        cfg["logging"]["log_dir"], cfg["logging"]["run_name"], use_wandb=cfg["logging"]["use_wandb"], config=cfg
    )

    best_wer = float("inf")
    patience_counter = 0
    global_step = 0
    loss_meter = AverageMeter()

    scaler = torch.cuda.amp.GradScaler(enabled=cfg["training"]["fp16"] and device == "cuda")

    for epoch in range(cfg["training"]["num_epochs"]):
        model.train()
        for batch_idx, batch in enumerate(train_loader):
            input_features = batch["input_features"].to(device)
            labels = batch["labels"].to(device)

            with torch.cuda.amp.autocast(enabled=cfg["training"]["fp16"] and device == "cuda"):
                outputs = model(input_features=input_features, labels=labels)
                loss = outputs.loss / cfg["training"]["grad_accumulation_steps"]

            scaler.scale(loss).backward()
            loss_meter.update(loss.item() * cfg["training"]["grad_accumulation_steps"])

            if (batch_idx + 1) % cfg["training"]["grad_accumulation_steps"] == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % cfg["training"]["logging_every_n_steps"] == 0:
                    logger.log_scalar("train/loss", loss_meter.avg, global_step)
                    logger.log_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                    print(f"epoch {epoch} step {global_step} loss {loss_meter.avg:.4f}")
                    loss_meter.reset()

                if global_step % cfg["training"]["eval_every_n_steps"] == 0:
                    wer_result, refs, hyps = evaluate(model, processor, val_loader, device, cfg["decoding"]["num_beams"])
                    logger.log_scalar("val/wer", wer_result.wer, global_step)
                    logger.log_scalar("val/cer", wer_result.cer, global_step)
                    print(f"  [eval] step {global_step} val WER {wer_result.wer:.4f} CER {wer_result.cer:.4f}")

                    if wer_result.wer < best_wer:
                        best_wer = wer_result.wer
                        patience_counter = 0
                        save_checkpoint(
                            Path(cfg["training"]["output_dir"]) / "best_model.pt",
                            model,
                            optimizer,
                            scheduler,
                            step=global_step,
                            epoch=epoch,
                            extra={"val_wer": best_wer},
                        )
                    else:
                        patience_counter += 1
                        if patience_counter >= cfg["training"]["early_stopping_patience"]:
                            print(f"Early stopping at step {global_step}, best val WER {best_wer:.4f}")
                            logger.close()
                            return best_wer

                if global_step % cfg["training"]["save_every_n_steps"] == 0:
                    save_checkpoint(
                        Path(cfg["training"]["output_dir"]) / f"checkpoint_step{global_step}.pt",
                        model,
                        optimizer,
                        scheduler,
                        step=global_step,
                        epoch=epoch,
                    )

    logger.close()
    print(f"Training complete. Best val WER: {best_wer:.4f}")
    return best_wer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    train(cfg)

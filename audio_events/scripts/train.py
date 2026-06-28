"""
audio_events/scripts/train.py

Trains the spectrogram-based CNN for audio event classification. Supports
ESC-50-style single-label (cross-entropy, fold-based cross-validation) and
AudioSet-style multi-label (BCE) datasets via --dataset-type.

Usage (ESC-50):
    python audio_events/scripts/train.py --config audio_events/configs/esc50.yaml

Usage (AudioSet-style multi-label):
    python audio_events/scripts/train.py --config audio_events/configs/audioset_multilabel.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, average_precision_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from audio_events.data.dataset import AudioSetStyleDataset, ESC50Dataset, audio_event_collate_fn
from audio_events.model import AudioCNNConfig, AudioEventCNN, audio_event_loss
from common.utils.audio import AudioConfig
from common.utils.training import AverageMeter, ExperimentLogger, load_yaml_config, save_checkpoint, set_seed


def build_datasets(cfg: dict):
    audio_cfg = AudioConfig(
        sample_rate=cfg["audio"]["sample_rate"], n_mels=cfg["audio"]["n_mels"],
        n_fft=cfg["audio"]["n_fft"], hop_length=cfg["audio"]["hop_length"],
    )

    if cfg["data"]["dataset_type"] == "esc50":
        train_ds = ESC50Dataset(
            cfg["data"]["csv_path"], cfg["data"]["audio_dir"], audio_cfg,
            folds=cfg["data"]["train_folds"], fixed_duration=cfg["data"]["fixed_duration"],
        )
        val_ds = ESC50Dataset(
            cfg["data"]["csv_path"], cfg["data"]["audio_dir"], audio_cfg,
            folds=cfg["data"]["val_folds"], fixed_duration=cfg["data"]["fixed_duration"],
        )
        num_classes = len(train_ds.classes)
        multi_label = False
    else:
        label_vocab = cfg["data"]["label_vocab"]
        train_ds = AudioSetStyleDataset(cfg["data"]["train_manifest"], label_vocab, audio_cfg, cfg["data"]["fixed_duration"])
        val_ds = AudioSetStyleDataset(cfg["data"]["val_manifest"], label_vocab, audio_cfg, cfg["data"]["fixed_duration"])
        num_classes = len(label_vocab)
        multi_label = True

    return train_ds, val_ds, num_classes, multi_label


@torch.no_grad()
def evaluate(model, dataloader, device, multi_label: bool):
    model.eval()
    all_logits, all_labels = [], []
    loss_meter = AverageMeter()

    for batch in dataloader:
        mels = batch["mels"].to(device)
        labels = batch["labels"].to(device)

        logits = model(mels)
        loss = audio_event_loss(logits, labels, multi_label)
        loss_meter.update(loss.item())

        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    metrics = {"loss": loss_meter.avg}
    if multi_label:
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy()
        try:
            metrics["map"] = average_precision_score(labels_np, probs, average="macro")
        except ValueError:
            metrics["map"] = 0.0
    else:
        preds = all_logits.argmax(dim=-1).numpy()
        metrics["accuracy"] = accuracy_score(all_labels.numpy(), preds)

    model.train()
    return metrics


def train(cfg: dict):
    set_seed(cfg["training"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds, val_ds, num_classes, multi_label = build_datasets(cfg)
    print(f"Train: {len(train_ds)} clips, Val: {len(val_ds)} clips, {num_classes} classes, multi_label={multi_label}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, collate_fn=audio_event_collate_fn, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=audio_event_collate_fn, num_workers=2
    )

    model_cfg = AudioCNNConfig(
        n_mels=cfg["audio"]["n_mels"], num_classes=num_classes, multi_label=multi_label,
        conv_channels=tuple(cfg["model"]["conv_channels"]), dropout=cfg["model"]["dropout"],
    )
    model = AudioEventCNN(model_cfg).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=cfg["training"]["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    logger = ExperimentLogger(
        cfg["logging"]["log_dir"], cfg["logging"]["run_name"], use_wandb=cfg["logging"]["use_wandb"], config=cfg
    )

    global_step = 0
    best_metric = -float("inf") if multi_label else -float("inf")  # higher mAP / accuracy is better
    loss_meter = AverageMeter()
    primary_metric_name = "map" if multi_label else "accuracy"

    for epoch in range(cfg["training"]["num_epochs"]):
        model.train()
        for batch in train_loader:
            mels = batch["mels"].to(device)
            labels = batch["labels"].to(device)

            logits = model(mels)
            loss = audio_event_loss(logits, labels, multi_label)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["max_grad_norm"])
            optimizer.step()

            loss_meter.update(loss.item())
            global_step += 1

            if global_step % cfg["training"]["logging_every_n_steps"] == 0:
                logger.log_scalar("train/loss", loss_meter.avg, global_step)
                loss_meter.reset()

        val_metrics = evaluate(model, val_loader, device, multi_label)
        logger.log_dict({f"val/{k}": v for k, v in val_metrics.items()}, epoch)
        scheduler.step(val_metrics["loss"])

        print(f"[epoch {epoch}] val_loss={val_metrics['loss']:.4f} val_{primary_metric_name}={val_metrics[primary_metric_name]:.4f}")

        if val_metrics[primary_metric_name] > best_metric:
            best_metric = val_metrics[primary_metric_name]
            save_checkpoint(
                Path(cfg["training"]["output_dir"]) / "best_model.pt", model, optimizer, epoch=epoch,
                extra={"val_metrics": val_metrics, "classes": getattr(train_ds, "classes", cfg["data"].get("label_vocab"))},
            )

    logger.close()
    print(f"Training complete. Best val {primary_metric_name}: {best_metric:.4f}")
    return best_metric


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    train(cfg)

"""
diarization/scripts/finetune_segmentation.py

Fine-tunes pyannote's segmentation model on a custom multi-speaker corpus
with RTTM annotations -- useful when your target domain (e.g. call-center
audio, meeting recordings with specific mic setups, noisy environments)
differs from pyannote's pretraining distribution (mostly broadcast/podcast/
meeting corpora like AMI, DIHARD, VoxConverse).

This trains the segmentation model's frame-wise multi-label speech-activity
detection head with a binary cross-entropy objective against RTTM-derived
frame labels. This is the "speaker modeling" training loop referenced
alongside the pretrained-embedding diarization pipeline in diarization/pipeline.py
-- using a pretrained embedding extractor is standard practice (training a
speaker embedding network from scratch needs corpora at VoxCeleb scale,
i.e. thousands of speakers), but the segmentation/VAD head benefits
meaningfully from in-domain fine-tuning on a few hours of your target audio.

Usage:
    python diarization/scripts/finetune_segmentation.py --config diarization/configs/finetune_segmentation.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.metrics.der import load_rttm
from common.utils.audio import load_audio
from common.utils.training import AverageMeter, ExperimentLogger, load_yaml_config, save_checkpoint, set_seed


class RTTMSegmentationDataset(Dataset):
    """
    Loads (audio_chunk, frame_labels) pairs from long-form audio + RTTM annotations.
    frame_labels: binary speech/non-speech per frame, derived by rasterizing
    RTTM segments onto a fixed frame grid (matching the segmentation model's
    output frame rate).
    """

    def __init__(
        self,
        audio_rttm_pairs: List[Tuple[str, str]],
        chunk_duration: float = 10.0,
        sample_rate: int = 16000,
        frame_rate: float = 58.0,   # ~pyannote segmentation-3.0 frame rate (steps per second)
    ):
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.frame_rate = frame_rate
        self.chunks = []

        for audio_path, rttm_path in audio_rttm_pairs:
            segments = load_rttm(rttm_path)
            waveform, sr = load_audio(audio_path, target_sr=sample_rate)
            total_duration = waveform.shape[-1] / sample_rate

            n_chunks = max(1, int(total_duration // chunk_duration))
            for i in range(n_chunks):
                chunk_start = i * chunk_duration
                chunk_end = min(chunk_start + chunk_duration, total_duration)
                self.chunks.append((audio_path, chunk_start, chunk_end, segments))

    def __len__(self):
        return len(self.chunks)

    def _rasterize_labels(self, segments, chunk_start, chunk_end) -> torch.Tensor:
        n_frames = int((chunk_end - chunk_start) * self.frame_rate)
        labels = torch.zeros(n_frames)
        for start, end, _speaker in segments:
            overlap_start = max(start, chunk_start)
            overlap_end = min(end, chunk_end)
            if overlap_start >= overlap_end:
                continue
            frame_start = int((overlap_start - chunk_start) * self.frame_rate)
            frame_end = int((overlap_end - chunk_start) * self.frame_rate)
            labels[frame_start:frame_end] = 1.0
        return labels

    def __getitem__(self, idx):
        audio_path, chunk_start, chunk_end, segments = self.chunks[idx]
        waveform, sr = load_audio(audio_path, target_sr=self.sample_rate)

        start_sample = int(chunk_start * self.sample_rate)
        end_sample = int(chunk_end * self.sample_rate)
        chunk_waveform = waveform[:, start_sample:end_sample]

        target_samples = int(self.chunk_duration * self.sample_rate)
        if chunk_waveform.shape[-1] < target_samples:
            pad = target_samples - chunk_waveform.shape[-1]
            chunk_waveform = F.pad(chunk_waveform, (0, pad))

        labels = self._rasterize_labels(segments, chunk_start, chunk_end)
        return {"waveform": chunk_waveform.squeeze(0), "labels": labels}


def collate_fn(batch):
    waveforms = torch.stack([b["waveform"] for b in batch])
    min_label_len = min(b["labels"].shape[0] for b in batch)
    labels = torch.stack([b["labels"][:min_label_len] for b in batch])
    return {"waveforms": waveforms, "labels": labels}


def build_audio_rttm_pairs(audio_dir: str, rttm_dir: str) -> List[Tuple[str, str]]:
    audio_dir, rttm_dir = Path(audio_dir), Path(rttm_dir)
    pairs = []
    for audio_path in sorted(audio_dir.glob("*.wav")):
        rttm_path = rttm_dir / f"{audio_path.stem}.rttm"
        if rttm_path.exists():
            pairs.append((str(audio_path), str(rttm_path)))
    return pairs


def train(cfg: dict):
    set_seed(cfg["training"]["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from pyannote.audio import Model

    model = Model.from_pretrained(cfg["model"]["base_model"], use_auth_token=cfg["model"].get("hf_token"))
    model.to(device)
    model.train()

    train_pairs = build_audio_rttm_pairs(cfg["data"]["train_audio_dir"], cfg["data"]["train_rttm_dir"])
    val_pairs = build_audio_rttm_pairs(cfg["data"]["val_audio_dir"], cfg["data"]["val_rttm_dir"])

    print(f"Found {len(train_pairs)} train and {len(val_pairs)} val audio/RTTM pairs.")

    train_ds = RTTMSegmentationDataset(train_pairs, chunk_duration=cfg["data"]["chunk_duration"])
    val_ds = RTTMSegmentationDataset(val_pairs, chunk_duration=cfg["data"]["chunk_duration"])

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])
    logger = ExperimentLogger(cfg["logging"]["log_dir"], cfg["logging"]["run_name"], config=cfg)

    global_step = 0
    best_val_loss = float("inf")
    loss_meter = AverageMeter()

    for epoch in range(cfg["training"]["num_epochs"]):
        model.train()
        for batch in train_loader:
            waveforms = batch["waveforms"].unsqueeze(1).to(device)
            labels = batch["labels"].to(device)

            scores = model(waveforms)  # [B, frames, classes]
            speech_logits = scores.mean(dim=-1)  # collapse multi-class head to a speech-activity proxy
            min_len = min(speech_logits.shape[1], labels.shape[1])

            loss = F.binary_cross_entropy_with_logits(speech_logits[:, :min_len], labels[:, :min_len])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["max_grad_norm"])
            optimizer.step()

            loss_meter.update(loss.item())
            global_step += 1

            if global_step % cfg["training"]["logging_every_n_steps"] == 0:
                logger.log_scalar("train/loss", loss_meter.avg, global_step)
                print(f"epoch {epoch} step {global_step} loss {loss_meter.avg:.4f}")
                loss_meter.reset()

        # Per-epoch validation
        val_loss = evaluate(model, val_loader, device)
        logger.log_scalar("val/loss", val_loss, epoch)
        print(f"[epoch {epoch}] val loss {val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(Path(cfg["training"]["output_dir"]) / "best_model.pt", model, optimizer, epoch=epoch, extra={"val_loss": best_val_loss})

    logger.close()
    print(f"Fine-tuning complete. Best val loss: {best_val_loss:.4f}")


@torch.no_grad()
def evaluate(model, dataloader, device) -> float:
    model.eval()
    meter = AverageMeter()
    for batch in dataloader:
        waveforms = batch["waveforms"].unsqueeze(1).to(device)
        labels = batch["labels"].to(device)
        scores = model(waveforms)
        speech_logits = scores.mean(dim=-1)
        min_len = min(speech_logits.shape[1], labels.shape[1])
        loss = F.binary_cross_entropy_with_logits(speech_logits[:, :min_len], labels[:, :min_len])
        meter.update(loss.item())
    model.train()
    return meter.avg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    train(cfg)

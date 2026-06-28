"""
common/utils/training.py

Shared training scaffolding: seeding, config loading, checkpointing,
and a thin experiment logger that writes to TensorBoard and optionally W&B.
Every component (asr/, tts/, diarization/, audio_events/) imports this
so training loops look the same and checkpoints are interchangeable in format.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_yaml_config(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Any = None,
    step: int = 0,
    epoch: int = 0,
    extra: Optional[dict] = None,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model_state_dict": model.state_dict(),
        "step": step,
        "epoch": epoch,
        "extra": extra or {},
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        state["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Any = None,
    map_location: str = "cpu",
) -> dict:
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in state and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(state["scheduler_state_dict"])
    return state


class ExperimentLogger:
    """
    Minimal unified logger: always writes JSONL + TensorBoard locally;
    W&B is optional and only activates if WANDB_API_KEY is set and
    use_wandb=True, so the smoke tests never require network access.
    """

    def __init__(self, log_dir: str | Path, run_name: str, use_wandb: bool = False, config: Optional[dict] = None):
        self.log_dir = Path(log_dir) / run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "metrics.jsonl"
        self._tb_writer = None
        self._wandb = None

        try:
            from torch.utils.tensorboard import SummaryWriter

            self._tb_writer = SummaryWriter(log_dir=str(self.log_dir))
        except ImportError:
            pass

        if use_wandb and os.environ.get("WANDB_API_KEY"):
            try:
                import wandb

                self._wandb = wandb
                wandb.init(project="speech-ai-system", name=run_name, config=config or {})
            except ImportError:
                pass

        if config is not None:
            cfg_dict = asdict(config) if is_dataclass(config) else config
            with open(self.log_dir / "config.json", "w") as f:
                json.dump(cfg_dict, f, indent=2, default=str)

    def log_scalar(self, name: str, value: float, step: int) -> None:
        record = {"step": step, "name": name, "value": float(value), "ts": time.time()}
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if self._tb_writer is not None:
            self._tb_writer.add_scalar(name, value, step)
        if self._wandb is not None:
            self._wandb.log({name: value}, step=step)

    def log_dict(self, metrics: dict, step: int) -> None:
        for k, v in metrics.items():
            self.log_scalar(k, v, step)

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.close()
        if self._wandb is not None:
            self._wandb.finish()


class AverageMeter:
    """Tracks running average of a scalar (loss, metric) over a window — standard training-loop helper."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1):
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)

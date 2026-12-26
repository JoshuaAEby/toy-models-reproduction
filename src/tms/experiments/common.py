"""Shared start-up for experiment scripts."""
from __future__ import annotations

import torch

from ..config import RunConfig
from ..env import configure_process, resolve_device
from ..seeding import seed_everything


def start(cfg: RunConfig) -> tuple[torch.device, dict]:
    """Order matters: env vars and precision before any CUDA call, then seeds, then the device."""
    precision = configure_process()
    seeding = seed_everything(cfg.seed, cfg.deterministic)
    seeding["precision"] = precision
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device, seeding


def ascii_bar(v: float, width: int = 10) -> str:
    v = max(0.0, min(1.0, v))
    return "#" * int(round(v * width)) + "." * (width - int(round(v * width)))

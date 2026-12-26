"""Seeding and determinism.

seed_everything() seeds Python, NumPy and torch (CPU and CUDA). With
deterministic=True it also turns on torch.use_deterministic_algorithms, which on
CUDA needs CUBLAS_WORKSPACE_CONFIG set before the first cuBLAS call. Call it at
the start of the process, before any CUDA tensor exists.

Note: bitwise replay also needs the same GPU model, driver, library versions and
the same number of instances in the batch (kernels are chosen by tensor shape).
"""
from __future__ import annotations

import os
import random
import warnings

import numpy as np
import torch

CUBLAS_CFG = ":4096:8"


def seed_everything(seed: int, deterministic: bool = False) -> dict:
    """Seed all RNGs; return a dict describing what was set, for the run record."""
    if deterministic:
        prev = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if prev not in (None, ":4096:8", ":16:8"):
            warnings.warn(f"CUBLAS_WORKSPACE_CONFIG={prev!r} is not a deterministic setting; overriding")
            prev = None
        if prev is None:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                warnings.warn("CUDA already initialised before seed_everything(deterministic=True); "
                              "CUBLAS_WORKSPACE_CONFIG may not take effect")
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_CFG
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)  # also seeds all CUDA devices
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    return {
        "seed": seed,
        "deterministic": deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


def derive_seed(*parts: int) -> int:
    """Deterministic 63-bit seed from integers (SplitMix64-style mixing), stable across Python versions."""
    x = 0x9E3779B97F4A7C15
    mask = (1 << 64) - 1
    for p in parts:
        x = (x ^ (int(p) & mask)) & mask
        x = (x + 0x9E3779B97F4A7C15) & mask
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        x = z ^ (z >> 31)
    return x >> 1

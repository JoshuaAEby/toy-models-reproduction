"""Per-run folders.

    runs/<exp>/<UTC stamp>_<name>/
        config.json       resolved config (every field, including defaults)
        env_start.json    environment record at start (git, GPU, nvidia-smi, versions)
        env_end.json      nvidia-smi and memory at the end
        diff.patch        `git diff HEAD` if the tree was dirty
        metrics.jsonl     one JSON object per line (training-loss traces, evals, ...)
        instances.jsonl   one line per instance (seed x sweep point): labels and final results
        weights.pt        final W and b for all instances (torch.save, CPU tensors)
        summary.json      status (running/ok/failed/interrupted), start/end times, wall-clock, extras

Use as a context manager so a crash still leaves summary.json with status "failed".
"""
from __future__ import annotations

import json
import math
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .config import RunConfig
from .env import environment_record, git_diff, utc_now


def _jsonable(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        return x.item() if x.ndim == 0 else x.tolist()
    if hasattr(x, "tolist") and not isinstance(x, (str, bytes)):  # numpy
        return x.tolist()
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


class Run:
    def __init__(self, cfg: RunConfig, device: torch.device, seeding_info: dict | None = None):
        self.cfg = cfg
        self.device = device
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = f"{stamp}_{cfg.name}" if cfg.name else stamp
        root = Path(cfg.runs_root) / cfg.exp
        root.mkdir(parents=True, exist_ok=True)
        d, k = root / base, 1
        while d.exists():
            k += 1
            d = root / f"{base}-{k}"
        self.dir = d
        self.seeding_info = seeding_info or {}
        self.extras: dict = {}
        self._metrics = None
        self._t0 = None

    # -- lifecycle -----------------------------------------------------------
    def __enter__(self) -> "Run":
        env = environment_record(self.device, "start")
        git = env.get("git", {})
        if self.cfg.require_clean and (git.get("commit") is None or git.get("dirty")):
            raise RuntimeError(f"require_clean is set but the git tree is not clean: {git}")
        self.dir.mkdir(parents=True)
        self.cfg.save(self.dir / "config.json")
        env["seeding"] = self.seeding_info
        self.write_json("env_start.json", env)
        if git.get("dirty"):
            (self.dir / "diff.patch").write_text(git_diff())
        self._t0 = time.time()
        self.start_utc = utc_now()
        self._write_summary("running")
        self._metrics = open(self.dir / "metrics.jsonl", "a", buffering=1)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        status = "ok"
        if exc_type is KeyboardInterrupt:
            status = "interrupted"
        elif exc_type is not None:
            status = "failed"
            self.extras["error"] = "".join(traceback.format_exception(exc_type, exc, tb))[-4000:]
        if self._metrics:
            self._metrics.close()
        try:
            self.write_json("env_end.json", environment_record(self.device, "end"))
        finally:
            self._write_summary(status)
        return False  # never swallow the exception

    # -- writers -------------------------------------------------------------
    def elapsed(self) -> float:
        return time.time() - self._t0 if self._t0 else 0.0

    def log(self, **record) -> None:
        record.setdefault("t", round(self.elapsed(), 4))
        self._metrics.write(json.dumps(_jsonable(record)) + "\n")

    def write_json(self, fname: str, obj: Any) -> Path:
        p = self.dir / fname
        p.write_text(json.dumps(_jsonable(obj), indent=2) + "\n")
        return p

    def write_jsonl(self, fname: str, rows: list[dict]) -> Path:
        p = self.dir / fname
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(_jsonable(r)) + "\n")
        return p

    def save_weights(self, **tensors) -> Path:
        p = self.dir / "weights.pt"
        torch.save({k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in tensors.items()}, p)
        return p

    def _write_summary(self, status: str) -> None:
        s = {"status": status, "run_dir": str(self.dir), "start_utc": getattr(self, "start_utc", None),
             "end_utc": None if status == "running" else utc_now(),
             "wall_clock_s": round(self.elapsed(), 3), **self.extras}
        self.write_json("summary.json", s)

"""Read runs back without pandas.

    from tms.load import list_runs, load_run
    runs = list_runs("runs", exp="repro-n2-m1", status="ok")
    r = runs[-1]
    r.config["lr"], r.env["torch_device"]["name"], r.summary["wall_clock_s"]
    r.metrics(kind="train")            # list of dicts from metrics.jsonl
    r.column("eval_loss")              # numpy array over instances.jsonl rows
    r.weights()["W"]                   # torch tensor (S, n, m)

Command line:  python -m tms.load runs [--exp NAME]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def iter_jsonl(p: Path):
    p = Path(p)
    if not p.exists():
        return
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


@dataclass
class RunRecord:
    dir: Path

    @cached_property
    def config(self) -> dict:
        return read_json(self.dir / "config.json")

    @cached_property
    def env(self) -> dict:
        return read_json(self.dir / "env_start.json")

    @cached_property
    def env_end(self) -> dict:
        p = self.dir / "env_end.json"
        return read_json(p) if p.exists() else {}

    @property
    def summary(self) -> dict:
        p = self.dir / "summary.json"
        return read_json(p) if p.exists() else {"status": "unknown"}

    def metrics(self, kind: str | None = None) -> list[dict]:
        return [r for r in iter_jsonl(self.dir / "metrics.jsonl") if kind is None or r.get("kind") == kind]

    @cached_property
    def instances(self) -> list[dict]:
        return list(iter_jsonl(self.dir / "instances.jsonl"))

    def column(self, key: str, rows: list[dict] | None = None) -> np.ndarray:
        rows = self.instances if rows is None else rows
        return np.array([r.get(key) for r in rows])

    def columns(self, rows: list[dict] | None = None) -> dict[str, np.ndarray]:
        rows = self.instances if rows is None else rows
        keys = list(dict.fromkeys(k for r in rows for k in r))
        return {k: self.column(k, rows) for k in keys}

    def json(self, name: str):
        return read_json(self.dir / name)

    def weights(self):
        import torch
        return torch.load(self.dir / "weights.pt", map_location="cpu", weights_only=True)

    def describe(self) -> str:
        s, c, e = self.summary, self.config, self.env
        dev = e.get("torch_device", {})
        smi = (e.get("nvidia_smi", {}).get("gpus") or [{}])[0]
        git = e.get("git", {})
        commit = (git.get("commit") or "none")[:10] + ("+dirty" if git.get("dirty") else "")
        return (f"{self.dir.name:40s} {s.get('status', '?'):11s} {s.get('wall_clock_s', 0):8.1f}s  "
                f"{dev.get('name', dev.get('device', '?'))[:26]:26s} {smi.get('power.limit', '-'):>7s}W  "
                f"seed={c.get('seed')} det={c.get('deterministic')} git={commit}")


def list_runs(root: str | Path = "runs", exp: str | None = None, status: str | None = None,
              **config_filters) -> list[RunRecord]:
    """Runs under root (optionally one experiment), oldest first, filtered by status and config values."""
    root = Path(root)
    pattern = f"{exp}/*/config.json" if exp else "*/*/config.json"
    out = []
    for cfgp in sorted(root.glob(pattern)):
        r = RunRecord(cfgp.parent)
        if status is not None and r.summary.get("status") != status:
            continue
        if any(r.config.get(k) != v for k, v in config_filters.items()):
            continue
        out.append(r)
    return out


def load_run(path: str | Path) -> RunRecord:
    return RunRecord(Path(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description="List TMS runs")
    ap.add_argument("root", nargs="?", default="runs")
    ap.add_argument("--exp", default=None)
    ap.add_argument("--status", default=None)
    a = ap.parse_args(argv)
    runs = list_runs(a.root, a.exp, a.status)
    for r in runs:
        print(f"{r.config.get('exp', '?'):16s} {r.describe()}")
    if not runs:
        print("no runs found")


if __name__ == "__main__":
    main()

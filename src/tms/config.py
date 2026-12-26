"""Run configuration: a dataclass plus an argparse builder generated from its fields.

Experiments subclass RunConfig to add their own fields. Every field becomes a
command-line flag (underscores -> dashes), so the saved config.json always holds
the fully resolved settings.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import typing
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class RunConfig:
    # identity
    exp: str = "scratch"            # experiment name: runs/<exp>/...
    name: str = ""                  # optional run label, appended to the folder name
    runs_root: str = "runs"
    notes: str = ""
    # model
    n_features: int = 5
    n_hidden: int = 2
    init: str = "xavier"            # "xavier": per-instance std sqrt(2/(n+m)); "notebook": as the official Colab (std depends on instance count)
    # optimisation (defaults = official TMS Colab notebook)
    steps: int = 10_000
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 0.01      # the Colab calls AdamW without weight_decay, so PyTorch's default 0.01 applies
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8
    # seeds and determinism
    seed: int = 0                   # base seed; instance init seeds and the data stream derive from it
    n_seeds: int = 1
    deterministic: bool = False     # torch.use_deterministic_algorithms(True) + CUBLAS_WORKSPACE_CONFIG
    # hardware
    device: str = "auto"            # "auto" -> cuda if available else cpu. Pick a GPU with CUDA_VISIBLE_DEVICES.
    # logging
    log_every: int = 500            # steps between metric lines (per-instance training loss)
    eval_batch: int = 8192          # fixed eval batch, identical for every instance at the same density
    eval_seed: int = 12345
    converge_check_frac: float = 0.8  # also evaluate at this fraction of steps, to flag runs still improving
    save_weights: bool = True
    require_clean: bool = False     # refuse to run from a dirty git tree (otherwise the diff is saved)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def from_dict(cls, d: dict):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def build_parser(cls: type = RunConfig, description: str | None = None) -> argparse.ArgumentParser:
    """Make an argparse parser with one flag per dataclass field, defaults from the class."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    hints = typing.get_type_hints(cls)
    for f in fields(cls):
        t = hints[f.name]
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()  # type: ignore[misc]
        origin = typing.get_origin(t)
        if t is bool:
            p.add_argument(_flag(f.name), default=default, action=argparse.BooleanOptionalAction)
        elif origin in (list, tuple):
            (elem,) = set(typing.get_args(t)) - {Ellipsis}
            p.add_argument(_flag(f.name), type=elem, nargs="+", default=default)
        elif t in (int, float, str):
            p.add_argument(_flag(f.name), type=t, default=default)
        else:
            raise TypeError(f"unsupported config field type {t} for {f.name}")
    return p


def parse_config(cls: type = RunConfig, argv: list[str] | None = None, description: str | None = None):
    args = build_parser(cls, description).parse_args(argv)
    d = vars(args)
    hints = typing.get_type_hints(cls)
    for k, v in d.items():
        if typing.get_origin(hints[k]) is tuple and isinstance(v, list):
            d[k] = tuple(v)
    return cls(**d)

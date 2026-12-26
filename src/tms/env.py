"""Process setup and the per-run environment record.

configure_process() must run before the first CUDA call: it sets
CUDA_DEVICE_ORDER=PCI_BUS_ID (so device numbers match nvidia-smi once the 3080 Ti
is in; choose a card with CUDA_VISIBLE_DEVICES) and pins fp32 matmuls with TF32
off. The 2070 has no TF32, but the 3080 Ti does, so the same code path is used on
both cards.

environment_record() collects: hostname, Python/torch/CUDA/NumPy versions, git
hash, dirty flag and changed files, GPU name, capability and PCI bus ID, the
nvidia-smi power limit, power draw, clocks, temperature and memory, other GPU
processes, the precision settings read back, and relevant environment variables.
"""
from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

SMI_FIELDS = [
    "name", "pci.bus_id", "driver_version", "pstate",
    "power.limit", "power.default_limit", "power.draw",
    "clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem",
    "temperature.gpu", "utilization.gpu", "memory.used", "memory.total",
]
ENV_VARS = ["CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS",
            "LABJOB_NAME", "AGENTJOB_NAME"]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def configure_process() -> dict:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return precision_settings()


def precision_settings() -> dict:
    return {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "default_dtype": str(torch.get_default_dtype()),
    }


def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        spec = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(spec)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", 0)  # torch.cuda.set_device needs an explicit index
    return device


def _run(cmd: list[str], cwd: Path | None = None, timeout: float = 20) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip() if p.returncode == 0 else (p.stderr.strip() or p.stdout.strip())
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, repr(e)


def repo_root() -> Path:
    """The git checkout that holds this package (src/tms/env.py -> repo root), else cwd."""
    here = Path(__file__).resolve().parents[2]
    return here if (here / ".git").exists() else Path.cwd()


def git_info(root: Path | None = None) -> dict:
    root = root or repo_root()
    rc, head = _run(["git", "rev-parse", "HEAD"], cwd=root)
    if rc != 0:
        return {"root": str(root), "commit": None, "dirty": None, "error": head}
    _, branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
    # Tracked changes plus untracked files that are not ignored: both mean the code differs from HEAD.
    _, status = _run(["git", "status", "--porcelain"], cwd=root)
    changed = [ln for ln in status.splitlines() if ln.strip()]
    return {"root": str(root), "commit": head, "branch": branch, "dirty": bool(changed), "changed": changed[:200]}


def git_diff(root: Path | None = None) -> str:
    _, out = _run(["git", "diff", "HEAD", "--binary"], cwd=root or repo_root(), timeout=60)
    return out


def nvidia_smi() -> dict:
    rc, out = _run(["nvidia-smi", f"--query-gpu={','.join(SMI_FIELDS)}", "--format=csv,noheader,nounits"])
    if rc != 0:
        return {"available": False, "error": out}
    gpus = []
    for line in out.splitlines():
        vals = [v.strip() for v in line.split(",")]
        gpus.append(dict(zip(SMI_FIELDS, vals)))
    rc2, apps = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    procs = []
    if rc2 == 0:
        for line in apps.splitlines():
            if line.strip():
                pid, pname, mem = [v.strip() for v in line.split(",", 2)]
                procs.append({"pid": pid, "process_name": pname, "used_memory_mib": mem, "self": pid == str(os.getpid())})
    return {"available": True, "gpus": gpus, "compute_apps": procs}


def torch_device_info(device: torch.device) -> dict:
    info = {"device": str(device), "cuda_available": torch.cuda.is_available()}
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update({
            "index": idx,
            "name": props.name,
            "capability": f"sm_{props.major}{props.minor}",
            "total_memory_mib": props.total_memory // 2**20,
            "pci_bus_id": getattr(props, "pci_bus_id", None),
            "pci_device_id": getattr(props, "pci_device_id", None),
            "arch_list": torch.cuda.get_arch_list(),
            "cudnn": torch.backends.cudnn.version(),
        })
    else:
        info["cpu"] = platform.processor() or platform.machine()
        info["torch_threads"] = torch.get_num_threads()
    return info


def environment_record(device: torch.device, phase: str = "start") -> dict:
    rec = {
        "phase": phase,
        "time_utc": utc_now(),
        "hostname": socket.gethostname(),
        "user": os.environ.get("USER") or os.environ.get("LOGNAME"),
        "pid": os.getpid(),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": np.__version__,
        "precision": precision_settings(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "env": {k: os.environ.get(k) for k in ENV_VARS},
        "torch_device": torch_device_info(device),
        "nvidia_smi": nvidia_smi(),
    }
    if phase == "start":
        rec["git"] = git_info()
    if device.type == "cuda":
        rec["cuda_max_memory_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    return rec

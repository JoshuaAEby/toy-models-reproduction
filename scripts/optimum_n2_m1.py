"""Best solution of the n=2, m=1 model at every point of a trained grid, without training.

    python scripts/optimum_n2_m1.py N2_M1_RUN_DIR [--out docs/results/n2_m1_optimum.json] [--procs 7]

The expected loss over the data distribution is written as an integral (both features on, one on, none on) and
minimised over (W1, W2, b1, b2) from five starts: keep feature 1, keep feature 2, opposite signs, and two
same-sign starts. The lowest result is the computed optimum. The same-sign results show where a worse local
minimum exists (positive-definite Hessian).
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

NQ1, NQ2 = 1000, 60
STARTS = {"keep1": lambda p: [1.0, 0.0, 0.0, p / 2], "keep2": lambda p: [0.0, 1.0, p / 2, 0.0],
          "opposite": lambda p: [1.0, -1.0, 0.0, 0.0],
          "same_a": lambda p: [0.4, 1.06, 0.01, -0.16], "same_b": lambda p: [1.06, 0.4, -0.16, 0.01]}


def grids():
    a = (torch.arange(NQ1) + 0.5) / NQ1
    g = (torch.arange(NQ2) + 0.5) / NQ2
    return a, *torch.meshgrid(g, g, indexing="ij")


def expected_loss(th, I, p, q):
    """Expected importance-weighted squared error, mean over the two features (as in training)."""
    a, X, Y = q
    w1, w2, b1, b2 = th

    def e(u, v):
        h = w1 * u + w2 * v
        return (((u - torch.relu(w1 * h + b1)) ** 2 + I * (v - torch.relu(w2 * h + b2)) ** 2) / 2).mean()

    z = torch.zeros_like(a)
    return p * p * e(X, Y) + p * (1 - p) * (e(a, z) + e(z, a)) + (1 - p) ** 2 * e(z[:1], z[:1])


def minimise(th, I, p, q):
    v = torch.tensor(th, requires_grad=True)
    opt = torch.optim.LBFGS([v], lr=1, max_iter=200, tolerance_grad=1e-10, tolerance_change=1e-14,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = expected_loss(v, I, p, q) / p          # scaled so sparse points are not treated as converged early
        l.backward()
        return l

    opt.step(closure)
    return v.detach()


def region(w1, w2, thr=0.5):
    if abs(w2) <= thr:
        return "not_learned"
    if abs(w1) <= thr:
        return "dedicated"
    return "superposition" if w1 * w2 < 0 else "other"


def solve(args):
    i, d, I, p = args
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    q, out = grids(), {}
    for name, start in STARTS.items():
        v = minimise(start(p), I, p, q)
        f = lambda t: expected_loss(t, I, p, q) / p
        eig = torch.linalg.eigvalsh(torch.autograd.functional.hessian(f, v))
        out[name] = {"theta": v.tolist(), "loss": expected_loss(v, I, p, q).item(), "min_eig": eig[0].item(),
                     "region": region(v[0].item(), v[1].item())}
    best = min(out, key=lambda k: out[k]["loss"])
    same = [k for k in ("same_a", "same_b") if out[k]["theta"][0] * out[k]["theta"][1] > 0.01 and
            out[k]["min_eig"] > 1e-4 and out[k]["loss"] > 1.001 * out[best]["loss"]]
    return {"i": i, "d": d, "importance2": I, "density": p, "best": best, "region": out[best]["region"],
            "same_sign_local_minimum": bool(same), "solutions": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", type=Path, default=Path("docs/results/n2_m1_optimum.json"))
    ap.add_argument("--procs", type=int, default=7)
    a = ap.parse_args()
    g = json.loads((Path(a.run) / "grid.json").read_text())
    jobs = [(i, d, float(I), float(p)) for i, I in enumerate(g["importances"]) for d, p in enumerate(g["densities"])]
    with get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(solve, jobs, chunksize=4)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res) + "\n")
    ch = {"not_learned": ".", "superposition": "S", "dedicated": "D", "other": "?"}
    ni, nd = len(g["importances"]), len(g["densities"])
    grid = np.array([r["region"] for r in res], dtype=object).reshape(ni, nd)
    same = np.array([r["same_sign_local_minimum"] for r in res]).reshape(ni, nd)
    trained = np.array(g["best_seed_region"], dtype=object)
    print("computed optimum | best trained seed | x = same-sign local minimum exists")
    for i in reversed(range(ni)):
        print(f"I2={g['importances'][i]:7.3f} |{''.join(ch[r] for r in grid[i])}| |{''.join(ch[r] for r in trained[i])}| "
              f"|{''.join('x' if s else ' ' for s in same[i])}|")
    diff = np.argwhere(grid != trained)
    print(f"disagree at {len(diff)} of {ni * nd} points")
    for i, d in diff:
        r = res[i * nd + d]
        print(f"  I2={r['importance2']:.3f} density={r['density']:.3f}: computed {grid[i, d]}, trained {trained[i, d]};",
              {k: (round(s["theta"][0], 2), round(s["theta"][1], 2), f"{s['loss']:.4e}") for k, s in r["solutions"].items()})


if __name__ == "__main__":
    main()

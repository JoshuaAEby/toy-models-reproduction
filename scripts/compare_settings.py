"""Compare training settings on the n=2, m=1 grid: how many seeds get stuck, and how clean the seed majority is.

    python scripts/compare_settings.py RUN_DIR [RUN_DIR ...]

Stuck: final weights with the same sign, at points where docs/results/n2_m1_optimum.json has a same-sign local minimum.
Clean: points where the majority region (worst seed dropped) equals the computed optimum.
"""
import json
import sys
from pathlib import Path

import numpy as np

from tms.load import load_run

opt = json.loads((Path(__file__).resolve().parents[1] / "docs/results/n2_m1_optimum.json").read_text())
region = np.array([r["region"] for r in opt])
valley = np.array([r["same_sign_local_minimum"] for r in opt])
print("| Learning rate | Batch | Steps | Stuck | Majority map matches optimum | Best-seed map matches optimum |\n|---|---|---|---|---|---|")
for path in sys.argv[1:]:
    run = load_run(path)
    c, g, cfg = run.columns(), run.json("grid.json"), run.config
    stuck = c["w1"].astype(float) * c["w2"].astype(float) > 0
    match = [int((np.array(g[k]).ravel() == region).sum()) for k in ("majority_region", "best_seed_region")]
    print(f"| {cfg['lr']:g} | {cfg['batch_size']:,} | {cfg['steps']:,} | {stuck[np.repeat(valley, cfg['n_seeds'])].mean():.0%} "
          f"| {match[0]} / {len(region)} | {match[1]} / {len(region)} |")

"""Figures for the README, drawn from saved runs (no training).

    python scripts/make_figures.py N20_M5_RUN_DIR N2_M1_RUN_DIR [--compare DEFAULT_RUN HIGH_LR_RUN] [--out docs/figures]

N2_M1_RUN_DIR gives the initial-sign figure and the phase map. With --compare the phase map uses these two runs
instead, and shows the seed majority at both learning rates.

Needs the optional extra: uv sync --extra figures
Writes n20_m5_sweep.png, n2_m1_phase_map.png, n2_m1_initial_signs.png and prints the numbers behind them.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch, Rectangle

from tms import analysis
from tms.load import load_run
from tms.seeding import generator

INK, INK2, AXIS, NEUTRAL = "#191919", "#666666", "#c2c2c2", "#efefef"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", [RED, NEUTRAL, BLUE])
REGION_COLORS = {"not_learned": "#d9d9d9", "superposition": ORANGE, "dedicated": BLUE, "other": "#f2a600"}
REGION_NAMES = {"not_learned": "feature 2 not learned", "superposition": "superposition",
                "dedicated": "feature 2 dedicated", "other": "other"}
BAND = dict(i_min=0.4, i_max=2.4, d_max=0.2)   # importance and density limits of the band used in the text

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.8,
                     "axes.titlecolor": INK, "figure.facecolor": "white", "savefig.dpi": 200})


def despine(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_n20(run, out: Path):
    w = run.weights()
    idx, sp = w["best_index"].tolist(), run.config["sparsities"]
    W, b = w["W"][idx], w["b"][idx]
    G, norms = analysis.gram(W).numpy(), analysis.feature_norms(W).numpy()
    nrep, x = analysis.n_represented(W, run.config["norm_threshold"]).tolist(), np.arange(W.shape[1])
    fig, ax = plt.subplots(3, len(sp), figsize=(12, 5.6), layout="constrained", sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.1, 1.1]})
    for j, S in enumerate(sp):
        im = ax[0, j].imshow(G[j], cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest", aspect="equal")
        ax[0, j].set_title(f"sparsity {S:g}\n{nrep[j]} of {len(x)} represented", fontsize=9)
        ax[0, j].set_yticks([0, 5, 10, 15, 19] if j == 0 else [])
        ax[1, j].bar(x, norms[j], color=BLUE, width=0.75)
        ax[2, j].bar(x, b[j].numpy(), color=BLUE, width=0.75)
        ax[2, j].axhline(0, color=AXIS, lw=0.8)
        ax[1, j].set_ylim(0, 1.15)
        ax[2, j].set_ylim(b.min().item() * 1.1, max(b.max().item() * 1.1, 0.05))
        for a in ax[1:, j]:
            despine(a)
            if j:
                a.tick_params(labelleft=False)
        ax[2, j].set_xticks([0, 5, 10, 15, 19])
        ax[2, j].set_xlabel("feature (0 = most important)", fontsize=8)
    ax[0, 0].set_ylabel("feature")
    ax[1, 0].set_ylabel(r"$\|W_i\|$")
    ax[2, 0].set_ylabel(r"bias $b_i$")
    cb = fig.colorbar(im, ax=ax[0, :], shrink=0.85, pad=0.01, ticks=[-1, 0, 1])
    cb.set_label(r"$W_i \cdot W_j$ (clipped to $\pm$1)")
    cb.outline.set_visible(False)
    fig.suptitle("20 features in 5 dimensions: more features are represented as sparsity rises (lowest-loss seed of "
                 f"{run.config['n_seeds']})", fontsize=11)
    fig.savefig(out)
    plt.close(fig)


def log_edges(v: np.ndarray) -> np.ndarray:
    """Cell edges of a geometric grid, so each cell is centred on its own value."""
    L = np.log(v)
    mid = (L[1:] + L[:-1]) / 2
    return np.exp(np.concatenate([[2 * L[0] - mid[0]], mid, [2 * L[-1] - mid[-1]]]))


def fig_phase(run, out: Path, high_lr=None):
    g = run.json("grid.json")
    I, D = np.array(g["importances"], float), np.array(g["densities"], float)
    names = list(analysis.REGIONS)
    cmap = ListedColormap([REGION_COLORS[r] for r in names])
    K, lr = run.config["n_seeds"], run.config["lr"]
    panels = [(g, "best_seed_region", f"Lowest-loss seed of {K}\nlearning rate {lr:g}"),
              (g, "majority_region", f"Majority of seeds, worst {g['drop_worst']} of {K} dropped\nlearning rate {lr:g}")]
    if high_lr is not None:
        h = high_lr.json("grid.json")
        differ = {k for k in run.config if run.config[k] != high_lr.config.get(k)} - {"lr", "name", "plot", "require_clean", "device"}
        assert not differ, f"runs differ in more than the learning rate: {differ}"
        panels.append((h, "majority_region", f"Majority of seeds, worst {h['drop_worst']} of {K} dropped\n"
                                             f"learning rate {high_lr.config['lr']:g}"))
    fig, ax = plt.subplots(1, len(panels), figsize=(4.7 * len(panels) + 0.6, 5.1), layout="constrained", sharey=True)
    de, ie = log_edges(D), log_edges(I)
    seen = set()
    for a, (src, key, title) in zip(ax, panels):
        code = np.array([[names.index(r) for r in row] for row in src[key]])
        seen |= {names[c] for c in np.unique(code)}
        a.pcolormesh(de, ie, code, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, edgecolors="white", linewidth=0.6)
        a.set(xscale="log", yscale="log", title=title, xlabel="density (probability a feature is non-zero)")
        a.set_xlim(de[0], de[-1])                              # dense left, sparse right
        a.set_xticks([1, 0.3, 0.1, 0.03, 0.01], ["1", "0.3", "0.1", "0.03", "0.01"])
        a.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        a.minorticks_off()
        a.spines[:].set_visible(False)
        d_in, i_in = np.where(D <= BAND["d_max"])[0], np.where((I > BAND["i_min"]) & (I < BAND["i_max"]))[0]
        x0, x1, y0, y1 = de[d_in[0]], de[d_in[-1] + 1], ie[i_in[0]], ie[i_in[-1] + 1]
        a.add_patch(Rectangle((x1, y0), x0 - x1, y1 - y0, fill=False, ec=INK, lw=1.4, ls="--", clip_on=False))
    ax[0].set_ylabel("importance of feature 2 (feature 1 = 1)")
    handles = [Patch(color=REGION_COLORS[r], label=REGION_NAMES[r]) for r in names if r in seen]
    handles.append(Patch(fill=False, ec=INK, ls="--", label="band analysed for stuck seeds"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
    fig.suptitle(f"2 features in 1 dimension, {run.config['steps']:,} steps: "
                 + ("the best solution is clean; how often training finds it depends on the learning rate"
                    if high_lr is not None else "clean regions for the best seed, speckle in the seed average"), fontsize=11)
    fig.savefig(out)
    plt.close(fig)


def fig_signs(run, out: Path) -> None:
    c, K = run.columns(), run.config["n_seeds"]
    assert run.config["init"] == "xavier", "initial weights are rebuilt from per-instance seeds"
    f = lambda k: c[k].astype(float)
    w1, w2, loss, I, D = map(f, ("w1", "w2", "eval_loss", "importance2", "density"))
    std = math.sqrt(2 / 3)
    init = np.array([(torch.randn(2, 1, generator=generator(int(s))) * std).flatten().tolist() for s in c["init_seed"]])
    best = loss.reshape(-1, K).argmin(1)
    best_is_S = np.repeat(c["region"].reshape(-1, K)[np.arange(len(best)), best] == "superposition", K)
    band = (I > BAND["i_min"]) & (I < BAND["i_max"]) & (D <= BAND["d_max"])
    assert best_is_S[band].all()
    same, stuck = init[:, 0] * init[:, 1] > 0, w1 * w2 > 0
    print(f"band: {band.sum()} seeds; same-sign start {same[band].sum()} ({same[band].mean():.1%}); "
          f"stuck {stuck[band].sum()} ({stuck[band].mean():.1%})")
    for name, m in (("same-sign", band & same), ("opposite-sign", band & ~same)):
        print(f"  {name} start: n={m.sum()} stuck={stuck[m].sum()} ({stuck[m].mean():.1%}) escaped={(~stuck[m]).sum()}")
    print(f"  basin predicted by initial sign: {(same == stuck)[band].mean():.1%}")
    fig, a = plt.subplots(figsize=(6.2, 5.6), layout="constrained")
    a.axhline(0, color=AXIS, lw=0.8)
    a.axvline(0, color=AXIS, lw=0.8)
    for m, col, mk, lab in ((band & ~stuck, BLUE, "o", "reached superposition"),
                            (band & stuck, ORANGE, "^", "stuck (final weights same sign)")):
        a.scatter(init[m, 0], init[m, 1], s=20, c=col, marker=mk, edgecolors="white", linewidths=0.4,
                  label=f"{lab}, n = {m.sum()}")
    lim = np.abs(init[band]).max() * 1.05
    a.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel=r"initial $W_1$", ylabel=r"initial $W_2$")
    despine(a)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, frameon=False)
    a.set_title("Initial relative sign predicts the final basin for "
                f"{(same == stuck)[band].mean():.0%} of seeds in the band", fontsize=11)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n20_run")
    ap.add_argument("n2_run")
    ap.add_argument("--compare", nargs=2, metavar=("DEFAULT_RUN", "HIGH_LR_RUN"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_n20(load_run(a.n20_run), a.out / "n20_m5_sweep.png")
    n2 = load_run(a.n2_run)
    if a.compare:
        fig_phase(load_run(a.compare[0]), a.out / "n2_m1_phase_map.png", load_run(a.compare[1]))
    else:
        fig_phase(n2, a.out / "n2_m1_phase_map.png")
    fig_signs(n2, a.out / "n2_m1_initial_signs.png")
    print("wrote", *sorted(str(p) for p in a.out.glob("*.png")))


if __name__ == "__main__":
    main()

"""Optional quick-look figures, saved in the run folder. matplotlib is the optional extra "figures"; every function
returns None and prints a note if it is missing. The README figures come from scripts/make_figures.py."""
from __future__ import annotations

from pathlib import Path


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("matplotlib not installed: skipping figure (text output and saved arrays are unaffected)")
        return None


def plot_n20_m5(gram_best, b_best, sparsities, path: Path):
    """Row of W^T W heatmaps and b bars, one column per sparsity (best seed each), like the paper."""
    plt = _plt()
    if plt is None:
        return None
    k = len(sparsities)
    fig, ax = plt.subplots(2, k, figsize=(2.3 * k, 4.6), gridspec_kw={"height_ratios": [3, 1]})
    for j, S in enumerate(sparsities):
        ax[0, j].imshow(gram_best[j], cmap="RdBu", vmin=-1, vmax=1)
        ax[0, j].set_title(f"S = {S:g}")
        ax[0, j].set_xticks([]); ax[0, j].set_yticks([])
        bb = b_best[j]
        ax[1, j].bar(range(len(bb)), bb, color=["tab:red" if v < 0 else "tab:blue" for v in bb])
        ax[1, j].set_xticks([])
        ax[1, j].axhline(0, color="k", lw=0.5)
    ax[0, 0].set_ylabel("W^T W"); ax[1, 0].set_ylabel("b")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_n2_m1(importances, densities, norm2, sup2, frac, path: Path):
    """Phase diagram: mean ||W_2||, mean superposition of feature 2 (worst seed dropped), and the
    per-point fraction of seeds in superposition (not in the paper)."""
    plt = _plt()
    if plt is None:
        return None
    import numpy as np
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ext = [np.log10(densities[0]), np.log10(densities[-1]), np.log10(importances[0]), np.log10(importances[-1])]
    for a, data, title in zip(ax, [norm2, sup2, frac],
                              ["mean ||W_2|| (worst seed dropped)", "mean superposition of feature 2",
                               "fraction of seeds in superposition"]):
        im = a.imshow(np.asarray(data), origin="lower", aspect="auto", extent=ext, cmap="viridis")
        a.set_xlabel("log10 density (1 - sparsity)")
        a.set_ylabel("log10 importance of feature 2")
        a.set_title(title, fontsize=10)
        fig.colorbar(im, ax=a)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

"""Sanity check: n=20 features, m=5 hidden, importance 0.7^i, at several sparsities.

    python -m tms.experiments.repro_n20_m5                  # paper settings (Colab training defaults)
    python -m tms.experiments.repro_n20_m5 --steps 2000     # quick check

Instances = sparsities x seeds. The paper shows one model per sparsity; here the lowest-eval-loss seed
per sparsity is the one plotted, and every seed is saved. The paper's text does not list the sparsities
in its figure, so the defaults are read as roughly 0, 0.7, 0.9, 0.97, 0.99, 0.997.

Pass (by eye, plus automatic checks printed at the end):
  * S = 0: about the 5 most important features have ||W_i|| near 1, the rest near 0.
  * As S rises, more features are represented, off-diagonal W^T W structure appears, and b turns
    negative for represented features.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .. import analysis
from ..config import RunConfig, parse_config
from ..model import ToyModel
from ..plot import plot_n20_m5
from ..runlog import Run
from ..seeding import derive_seed
from ..train import train
from .common import ascii_bar, start


@dataclass
class Config(RunConfig):
    exp: str = "repro-n20-m5"
    n_features: int = 20
    n_hidden: int = 5
    n_seeds: int = 3
    importance_decay: float = 0.7
    sparsities: tuple[float, ...] = (0.0, 0.7, 0.9, 0.97, 0.99, 0.997)
    norm_threshold: float = 0.5
    plot: bool = True


def main(argv=None) -> dict:
    cfg = parse_config(Config, argv, description=__doc__)
    device, seeding = start(cfg)
    n, P, K = cfg.n_features, len(cfg.sparsities), cfg.n_seeds
    labels = [(p, k) for p in range(P) for k in range(K)]       # point-major, seed-minor
    S = len(labels)
    imp = (cfg.importance_decay ** torch.arange(n, dtype=torch.float32))[None].repeat(S, 1)
    dens = torch.tensor([1.0 - cfg.sparsities[p] for p, _ in labels])[:, None].repeat(1, n)
    init_seeds = [derive_seed(cfg.seed, 2, p, k) for p, k in labels]

    with Run(cfg, device, seeding) as run:
        model = ToyModel(n, cfg.n_hidden, imp, dens, cfg.init, init_seeds, cfg.seed, device)
        res = train(model, cfg, run)
        W, b = model.W.detach().cpu(), model.b.detach().cpu()
        norms = analysis.feature_norms(W)
        sup = analysis.superposition_score(W)
        nrep = analysis.n_represented(W, cfg.norm_threshold)
        rows = []
        for s, (p, k) in enumerate(labels):
            rows.append({"instance": s, "point": p, "seed_index": k, "init_seed": init_seeds[s],
                         "sparsity": cfg.sparsities[p], "density": 1 - cfg.sparsities[p],
                         "eval_loss": res["eval_loss"][s], "rel_drop_last_window": res["rel_drop_last_window"][s],
                         "n_represented": nrep[s], "norms": norms[s], "superposition": sup[s], "b": b[s]})
        run.write_jsonl("instances.jsonl", rows)

        best = [min(range(K), key=lambda k: res["eval_loss"][p * K + k].item()) for p in range(P)]
        best_idx = [p * K + best[p] for p in range(P)]
        G = analysis.gram(W)
        if cfg.save_weights:
            run.save_weights(W=W, b=b, importance=imp.cpu(), density=dens.cpu(), labels=torch.tensor(labels),
                             best_index=torch.tensor(best_idx))

        print(f"\nrun: {run.dir}\n{res['steps_per_s']:.0f} steps/s, {S} instances, device {device}")
        print("best seed per sparsity: number represented (||W_i|| > %.2g), then ||W_i|| per feature (0-9 scale)"
              % cfg.norm_threshold)
        for p, s in enumerate(best_idx):
            digits = "".join(str(min(9, int(v * 9.999))) for v in norms[s].tolist())
            print(f"  S={cfg.sparsities[p]:<6g} n_rep={int(nrep[s]):2d}  loss={res['eval_loss'][s]:.3e}  |{digits}|")

        # automatic checks (heuristics for the by-eye criteria above)
        checks = {}
        s0 = best_idx[0]
        top = norms[s0, : cfg.n_hidden]
        rest = norms[s0, cfg.n_hidden:]
        checks["S0_top_m_near_1"] = bool((top > 0.8).all())
        checks["S0_rest_near_0"] = bool((rest < 0.2).all())
        counts = [int(nrep[s]) for s in best_idx]
        checks["n_rep_grows_with_S"] = counts[-1] > counts[0] and all(b2 >= b1 - 1 for b1, b2 in zip(counts, counts[1:]))
        sL = best_idx[-1]
        rep = norms[sL] > cfg.norm_threshold
        checks["b_negative_for_represented_at_max_S"] = bool((b[sL][rep] < 0).float().mean() > 0.5) if rep.any() else False
        offd = G[sL] - torch.diag_embed(torch.diagonal(G[sL]))
        checks["offdiag_structure_at_max_S"] = bool(offd.abs().max() > 0.2)
        stalled = (res["rel_drop_last_window"] > 0.01).sum().item()
        checks["converged_(<=1%_drop_last_20%)"] = stalled == 0
        for k_, v in checks.items():
            print(f"  [{'PASS' if v else 'WARN'}] {k_}")
        if stalled:
            print(f"  {stalled}/{S} instances still improved >1% over the last {100*(1-cfg.converge_check_frac):.0f}% of steps")
        summary = {"checks": checks, "best_index": best_idx, "n_represented_best": counts,
                   "steps_per_s": res["steps_per_s"], "train_seconds": res["train_seconds"]}
        run.write_json("result.json", summary)
        run.extras.update({"checks_passed": all(checks.values())})
        if cfg.plot:
            out = plot_n20_m5([G[s].numpy() for s in best_idx], [b[s].numpy() for s in best_idx],
                              cfg.sparsities, run.dir / "n20_m5.png")
            if out:
                print(f"figure: {out}")
    return summary


if __name__ == "__main__":
    main()

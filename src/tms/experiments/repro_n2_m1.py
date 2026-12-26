"""Phase diagram: n=2 features, m=1 hidden. Feature 1 has importance 1; the extra feature's importance
runs 0.1 to 10 and the density of both features runs 1 to 0.01 (log grids). 10 seeds per point,
each from a cold start, all trained in one batched job (20 x 20 x 10 = 4000 instances by default).

    python -m tms.experiments.repro_n2_m1
    python -m tms.experiments.repro_n2_m1 --steps 30000        # if the sparse corner has not converged

As in the paper: at each point drop the highest-loss seed and average the other nine (||W_2|| and the
superposition score of feature 2). Also saved: the fraction of all seeds in each region per point
(not published in the paper), a first look at metastability near the first-order boundary.

The paper's axis says "sparsity from 1.0 to 0.01"; sparsity 1.0 would be all-zero data, so it is read
as density.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .. import analysis
from ..config import RunConfig, parse_config
from ..model import ToyModel
from ..plot import plot_n2_m1
from ..runlog import Run
from ..seeding import derive_seed
from ..train import train
from .common import start

CHAR = {"not_learned": ".", "superposition": "S", "dedicated": "D", "other": "?"}


@dataclass
class Config(RunConfig):
    exp: str = "repro-n2-m1"
    n_features: int = 2
    n_hidden: int = 1
    n_seeds: int = 10
    importance_min: float = 0.1
    importance_max: float = 10.0
    n_importance: int = 20
    density_max: float = 1.0
    density_min: float = 0.01
    n_density: int = 20
    norm_threshold: float = 0.5
    drop_worst: int = 1
    log_every: int = 1000
    plot: bool = True


def main(argv=None) -> dict:
    cfg = parse_config(Config, argv, description=__doc__)
    assert cfg.n_features == 2 and cfg.n_hidden == 1, "this script is for n=2, m=1"
    device, seeding = start(cfg)
    imps = np.geomspace(cfg.importance_min, cfg.importance_max, cfg.n_importance)
    dens = np.geomspace(cfg.density_max, cfg.density_min, cfg.n_density)
    NI, ND, K = len(imps), len(dens), cfg.n_seeds
    labels = [(i, d, k) for i in range(NI) for d in range(ND) for k in range(K)]
    S = len(labels)
    imp_t = torch.tensor([[1.0, imps[i]] for i, _, _ in labels], dtype=torch.float32)
    den_t = torch.tensor([[dens[d], dens[d]] for _, d, _ in labels], dtype=torch.float32)
    init_seeds = [derive_seed(cfg.seed, 2, i, d, k) for i, d, k in labels]

    with Run(cfg, device, seeding) as run:
        model = ToyModel(2, 1, imp_t, den_t, cfg.init, init_seeds, cfg.seed, device)
        res = train(model, cfg, run)
        W, b = model.W.detach().cpu(), model.b.detach().cpu()
        norms = analysis.feature_norms(W)               # (S, 2)
        sup = analysis.superposition_score(W)            # (S, 2)
        regions = analysis.n2m1_region(W, cfg.norm_threshold)
        loss = res["eval_loss"]
        rows = [{"instance": s, "imp_index": i, "dens_index": d, "seed_index": k, "init_seed": init_seeds[s],
                 "importance2": float(imps[i]), "density": float(dens[d]), "eval_loss": loss[s],
                 "rel_drop_last_window": res["rel_drop_last_window"][s],
                 "w1": W[s, 0, 0], "w2": W[s, 1, 0], "b1": b[s, 0], "b2": b[s, 1],
                 "norm2": norms[s, 1], "sup2": sup[s, 1], "region": regions[s]}
                for s, (i, d, k) in enumerate(labels)]
        run.write_jsonl("instances.jsonl", rows)

        # per-point aggregates, paper style: drop the worst `drop_worst` seeds by eval loss, average the rest
        L = loss.view(NI, ND, K)
        keep = L.argsort(dim=-1)[..., : K - cfg.drop_worst]
        n2 = torch.gather(norms[:, 1].view(NI, ND, K), -1, keep).mean(-1)
        s2 = torch.gather(sup[:, 1].view(NI, ND, K), -1, keep).mean(-1)
        reg = np.array(regions).reshape(NI, ND, K)
        frac = {r: (reg == r).mean(-1) for r in analysis.REGIONS}
        # region of the averaged point = majority among kept seeds
        keep_np = keep.numpy()
        majority = np.empty((NI, ND), dtype=object)
        for i in range(NI):
            for d in range(ND):
                vals, cnt = np.unique(reg[i, d, keep_np[i, d]], return_counts=True)
                majority[i, d] = vals[cnt.argmax()]
        # region of the lowest-loss seed: a second view, since seeds stuck in a higher-loss local minimum
        # survive the drop-one average when there are more than one of them
        best_k = L.argmin(dim=-1).numpy()
        best = np.array([[reg[i, d, best_k[i, d]] for d in range(ND)] for i in range(NI)], dtype=object)
        stalled = (res["rel_drop_last_window"] > 0.01).view(NI, ND, K).float().mean(-1)

        grid = {"importances": imps, "densities": dens, "mean_norm2": n2, "mean_sup2": s2,
                "majority_region": majority.tolist(), "best_seed_region": best.tolist(), "region_fraction": frac,
                "fraction_still_improving": stalled, "drop_worst": cfg.drop_worst,
                "norm_threshold": cfg.norm_threshold}
        run.write_json("grid.json", grid)
        if cfg.save_weights:
            run.save_weights(W=W, b=b, importance=imp_t, density=den_t, labels=torch.tensor(labels))

        print(f"\nrun: {run.dir}\n{res['steps_per_s']:.0f} steps/s, {S} instances, device {device}")
        print("majority region (worst seed dropped): . not learned, S superposition, D dedicated, ? other")
        print("rows: importance of feature 2 (top = high); columns: density 1 (left) -> %g (right)" % cfg.density_min)
        for i in reversed(range(NI)):
            line = "".join(CHAR[majority[i, d]] for d in range(ND))
            mixed = "".join(str(min(9, int(round(K * frac['superposition'][i, d])))) if 0 < frac['superposition'][i, d] < 1
                            else " " for d in range(ND))
            bline = "".join(CHAR[best[i, d]] for d in range(ND))
            print(f"  I2={imps[i]:7.3f} |{line}|  best seed |{bline}|  superposition seeds/{K}: |{mixed}|")

        # corner checks against the paper's arrangement. Only corners whose region does not depend on
        # where the boundaries sit: at very low density superposition can win even at I2 = 10, since
        # the two features rarely collide, so the sparse high-importance corner is not checked.
        checks = {
            "high_importance_dense_is_dedicated": majority[NI - 1, 0] == "dedicated",
            "low_importance_dense_not_learned": majority[0, 0] == "not_learned",
            "importance_1_sparse_is_superposition": majority[int(np.argmin(abs(np.log(imps)))), ND - 1] == "superposition",
            "all_three_regions_present": len({str(v) for v in majority.ravel()} & {"not_learned", "superposition", "dedicated"}) == 3,
            "converged_(<=1%_drop_last_20%)": bool((stalled == 0).all()),
        }
        for k_, v in checks.items():
            print(f"  [{'PASS' if v else 'WARN'}] {k_}")
        if not checks["converged_(<=1%_drop_last_20%)"]:
            worst = np.unravel_index(int(stalled.argmax()), stalled.shape)
            print(f"  still improving: {int((stalled > 0).sum())} of {NI*ND} points; worst at "
                  f"I2={imps[worst[0]]:.3g}, density={dens[worst[1]]:.3g} ({stalled[worst].item():.0%} of seeds)")
        summary = {"checks": checks, "steps_per_s": res["steps_per_s"], "train_seconds": res["train_seconds"],
                   "region_counts": {r: int((reg == r).sum()) for r in analysis.REGIONS}}
        run.write_json("result.json", summary)
        run.extras.update({"checks_passed": all(checks.values())})
        if cfg.plot:
            out = plot_n2_m1(imps, dens, n2.numpy(), s2.numpy(), frac["superposition"], run.dir / "n2_m1.png")
            if out:
                print(f"figure: {out}")
    return summary


if __name__ == "__main__":
    main()

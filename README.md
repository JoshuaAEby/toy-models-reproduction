# Toy Models of Superposition: a small reproduction

A reproduction of two experiments from [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
(Elhage et al., 2022), with a look at why some seeds in the two-feature model end in a worse solution.

The model is `x' = ReLU(WᵀW x + b)`, trained to reconstruct sparse features of differing importance through
fewer hidden dimensions than there are features.

**Status: a qualitative reproduction.** The main features of the paper's results appear. The boundaries between
regions have not been compared with the paper's figure. See [Limits](#limits).

## 1. Sparsity sweep: 20 features, 5 dimensions

![Weight overlaps, feature norms and biases at six sparsities](docs/figures/n20_m5_sweep.png)

- With dense data (sparsity 0), exactly the 5 most important features are represented (‖W_i‖ > 0.5).
- The count rises to 14 at sparsity 0.997, with interference between features (off-diagonal overlaps) and
  mostly negative biases on the represented features.

## 2. Phase map: 2 features, 1 dimension

![Region maps for the best seed and for the seed majority](docs/figures/n2_m1_phase_map.png)

A 20 × 20 grid of feature-2 importance and density, 10 seeds per point, 30,000 steps.

- The lowest-loss seed at each point gives three contiguous regions: feature 2 not learned, feature 2 given the
  dimension, and superposition (both features stored with opposite signs), which widens as density falls.
- Dropping the worst seed and taking the majority of the other nine leaves speckle, because at many points more
  than one seed is stuck in a higher-loss solution.

## 3. What predicts a stuck seed

![Initial weights of the band's seeds, marked by outcome](docs/figures/n2_m1_initial_signs.png)

In the dashed band above (importance 0.4 to 2.4, density 0.2 or less; 1,040 seeds) the best seed is always in
superposition. A seed counts as stuck if its two weights end with the same sign.

| Initial signs | Seeds | Stuck | Reached superposition |
|---|---|---|---|
| Same | 527 | 480 (91.1%) | 47 |
| Opposite | 513 | 6 (1.2%) | 507 |

- The initial relative sign predicts the outcome for 94.9% of these seeds.
- It is not the whole story. Same-sign seeds escape more often at the band's lowest and highest importance (22%)
  and at its two highest densities (24%), and when one initial weight is small.
- Stuck seeds have a median 18 times the loss of the best seed at the same point. Training for 30,000 steps
  instead of 10,000 changes the stuck share only from 46.9% to 46.7%.

This is consistent with a local minimum chosen mostly by the initial signs. A possible mechanism is a barrier where
a weight must pass through zero to change sign. That has not been tested.

## Limits

- **Boundaries not checked.** The region boundaries have not been compared with the paper's figure, or with a direct
  minimisation of the loss.
- **Training settings are assumed.** The paper does not state them. They come from the
  [authors' notebook](https://github.com/anthropics/toy-models-of-superposition) (AdamW, learning rate 1e-3, batch
  1,024, 10,000 steps), which has no cell for either experiment here. Initialisation differs: each model is
  initialised separately, because the notebook's scale depends on how many models share a batch.
- **The sparsities in section 1 were read off a figure,** not taken from the text.
- **One base seed (0).** That gives 3 seeds per sparsity in section 1 and 10 per grid point in section 2.
- **Not fully converged.** At 30,000 steps, 24 of the 400 grid points still have at least one seed whose loss fell by
  more than 1% over the last 20% of training (0.6% of all seeds). Neither region map changed between 10,000 and
  30,000 steps.
- **The 0.5 norm threshold** for "represented", and for the region labels, is a choice made here.

## Running it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.14. A CUDA GPU is optional.

```
uv sync --extra figures
uv run python -m unittest discover -s tests -t .
uv run python -m tms.experiments.repro_n20_m5
uv run python -m tms.experiments.repro_n2_m1 --steps 30000
uv run python scripts/make_figures.py runs/repro-n20-m5/<run> runs/repro-n2-m1/<run>
```

On an RTX 2070 (170 W limit) the two experiments took 10 s and 140 s. The section 1 run was bitwise identical when
repeated on that machine. Each run saves its configuration, environment, metrics and weights under `runs/`.

## How this was made

Most of the code, the figures and the first draft of this page were written with Claude (Anthropic).

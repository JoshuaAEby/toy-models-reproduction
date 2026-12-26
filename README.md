# Toy Models of Superposition: reproduction (current: phase 1)

A reproduction of two experiments from [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
(Elhage et al., 2022), with a look at why some seeds in the two-feature model end in a worse solution.

The model is `x' = ReLU(WᵀW x + b)`, trained to reconstruct sparse features of differing importance through
fewer hidden dimensions than there are features.

**Status: a qualitative reproduction.** The main features of the paper's results appear, and the region boundaries in the
two-feature model match the paper's figure to within the grid spacing used here. One difference remains: at
the notebook's learning rate the seed average is speckled here and nearly clean in the paper. A larger learning rate
removes the speckle, but whether the paper used one is unknown. See [Limits](#limits).

## 1. Sparsity sweep: 20 features, 5 dimensions

![Weight overlaps, feature norms and biases at six sparsities](docs/figures/n20_m5_sweep.png)

- With dense data (sparsity 0), exactly the 5 most important features are represented (‖W_i‖ > 0.5).
- The count rises to 14 at sparsity 0.997, with interference between features (off-diagonal overlaps) and
  negative biases on all 14 of them.

## 2. Phase map: 2 features, 1 dimension

![Region maps: best seed, seed majority at learning rate 0.001, and seed majority at 0.1](docs/figures/n2_m1_phase_map.png)

A 20 × 20 grid of feature-2 importance and density, 10 seeds per point, 10,000 steps. The first two maps are identical
at 30,000 steps.

- The lowest-loss seed at each point gives three contiguous regions: feature 2 not learned, feature 2 given the
  dimension, and superposition (both features stored with opposite signs), which widens as density falls.
- Dropping the worst seed and taking the majority of the other nine leaves speckle, because at many points more
  than one seed is stuck in a higher-loss solution.
- At 100 times the learning rate, from the same initial weights, most seeds escape and the majority map is nearly clean.
  The larger rate was tried after seeing the speckle; the notebook's 0.001 is the default throughout (section 4).

### Checking the boundaries

`scripts/optimum_n2_m1.py` finds the best solution at each grid point directly, by minimising the expected loss from
five starting points instead of training ([results](docs/results/n2_m1_optimum.json)).

- It agrees with the lowest-loss trained seed at 398 of 400 points. The other two lie on a boundary, where the
  competing solutions differ in loss by less than 1%.
- The boundary in the paper's empirical diagram, read from the image, falls in the same grid interval as the computed
  one at all 20 importances.
- The paper's theoretical boundary lies at slightly lower density, by less than one grid step. That is expected, since
  it fixes the weights at 0 and ±1 while here they are free.

## 3. What predicts a stuck seed

![Initial weights of the band's seeds, marked by outcome](docs/figures/n2_m1_initial_signs.png)

In the dashed band above (importance 0.4 to 2.4, density 0.2 or less; 1,040 seeds) the best seed is always in
superposition. A seed counts as stuck if its two weights end with the same sign. These numbers are from the
30,000-step run at learning rate 0.001.

| Initial signs | Seeds | Stuck | Reached superposition |
|---|---|---|---|
| Same | 527 | 480 (91.1%) | 47 |
| Opposite | 513 | 6 (1.2%) | 507 |

- The initial relative sign predicts the outcome for 94.9% of these seeds.
- It is not the whole story. Same-sign seeds escape more often at the band's lowest and highest importance (22%)
  and at its two highest densities (24%), and when one initial weight is small.
- Stuck seeds have a median 18 times the loss of the best seed at the same point. Training for 30,000 steps
  instead of 10,000 changes the stuck share only from 46.9% to 46.7%.

**The stuck state is a real local minimum.** The direct minimisation finds a worse solution with same-sign weights,
stable to every small change, at 131 of the 400 points. Those points are the only ones where seeds get stuck: 590 of
their 1,310 seeds do, and none of the 1,750 seeds at the other superposition points. At three points checked, the loss
rises by 1% to 4% between the stuck and the best solution and peaks where a weight passes through zero.

**Related work.** Tom McGrath's comment in the paper's
[Comments & Replications](https://transformer-circuits.pub/2022/toy_model/index.html#comments) solves this model
without biases. It reports a solution with similar rather than opposite weights, loss surfaces with two minima, and
that the global minimum can have the smaller basin. The results here look like the same effect with biases included.

## 4. A larger learning rate frees most stuck seeds

The same grid and the same initial weights, with 10,000 steps at other learning rates and batch sizes. "Stuck" is the
share of seeds with same-sign final weights at the 131 points that have the second minimum.

| Learning rate | Batch | Stuck | Majority map matches the computed optimum |
|---|---|---|---|
| 0.001 (default here) | 1,024 | 47% | 337 of 400 |
| 0.001 | 128 | 47% | 337 |
| 0.001 | 16 | 46% | 333 |
| 0.003 | 1,024 | 45% | 341 |
| 0.01 | 1,024 | 41% | 345 |
| 0.01 | 32 | 23% | 351 |
| 0.03 | 1,024 | 29% | 368 |
| 0.03 | 128 | 13% | 392 |
| 0.1 | 1,024 | 8% | 396 |

- Learning rate matters most. Smaller batches help only when the steps are already large.
- The best seed matches the computed optimum at 396 to 400 points at every setting, so what changes is how often
  training finds the best solution, not what it is.
- The cost is noise: at 0.1, seeds that reach superposition end with about 10% higher loss than at 0.001.

So training settings alone can produce either a speckled or a nearly clean map. This does not show which settings the
paper used; the notebook's default is 0.001. Each setting was run once, with one base seed.

## Limits

- **The difference in speckle is not settled.** The paper also drops the worst of ten seeds, but its empirical diagram
  is nearly clean. A larger learning rate reproduces that (section 4); the notebook's initialisation does not (47% of
  the band's seeds still get stuck). The paper does not state its training settings.
- **The boundary comparison is coarse.** It uses 20 densities per importance and values read from an image.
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
uv run python -m tms.experiments.repro_n2_m1
uv run python -m tms.experiments.repro_n2_m1 --lr 0.1
uv run python scripts/make_figures.py runs/repro-n20-m5/<run> runs/repro-n2-m1/<30,000-step run> \
    --compare runs/repro-n2-m1/<default run> runs/repro-n2-m1/<0.1 run>
```

On an RTX 2070 (170 W limit) the two experiments took 10 s and 140 s. The section 1 run was bitwise identical when
repeated on that machine. Each run saves its configuration, environment, metrics and weights under `runs/`.

## How this was made

Most of the code, the figures and the first draft of this page were written with Claude (Anthropic).

"""Toy Models of Superposition (TMS) reproduction and sweep code.

Modules:
    config    RunConfig dataclass and an argparse builder for it
    seeding   seed helper with optional deterministic mode
    env       process setup (GPU order, fp32 precision) and the environment record
    runlog    per-run folders: config, environment, metrics JSONL, weights
    model     ReLU-output toy model with an instance axis (seeds x sweep points)
    train     training loop and fixed-batch evaluation
    analysis  feature norms, superposition scores, n=2/m=1 region labels
    load      read runs back without pandas
    plot      optional matplotlib figures (skipped if matplotlib is missing)
"""


def main() -> None:
    # Kept from the uv scaffold (the `tms` script entry in pyproject.toml).
    print("Hello from tms!")

"""Training loop for ToyModel: AdamW, constant learning rate, one data stream per run."""
from __future__ import annotations

import time

import torch

from .config import RunConfig
from .model import ToyModel
from .seeding import derive_seed, generator


def eval_batch(cfg: RunConfig, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = generator(cfg.eval_seed)
    return torch.rand(cfg.eval_batch, n, generator=g), torch.rand(cfg.eval_batch, n, generator=g)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(model: ToyModel, cfg: RunConfig, run=None, data_seed: int | None = None) -> dict:
    """Train all instances together. The training loss is the sum of per-instance mean losses.

    Logs to run (if given) every cfg.log_every steps: the per-instance training loss averaged over the
    window since the last log line. Evaluates on the fixed eval batch at cfg.converge_check_frac of the
    steps and at the end. Returns per-instance eval losses and timing.

    Note: the data stream is drawn for the whole batch at once, so an instance run alone does not see
    the same samples as inside a batch. That does not matter statistically; it is recorded here.
    """
    dev = model.W.device
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
                            eps=cfg.adam_eps, weight_decay=cfg.weight_decay)
    gen = generator(derive_seed(cfg.seed, 1) if data_seed is None else data_seed, dev)
    u_eval, v_eval = eval_batch(cfg, model.n)
    check_step = max(1, int(round(cfg.converge_check_frac * cfg.steps)))
    window = torch.zeros(model.S, device=dev)
    wcount = 0
    eval_check = None
    _sync(dev)
    t0 = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        x = model.sample(cfg.batch_size, gen)
        loss_i = model.loss_per_instance(x, model(x))
        opt.zero_grad(set_to_none=True)
        loss_i.sum().backward()
        opt.step()
        window += loss_i.detach()
        wcount += 1
        if run is not None and (step % cfg.log_every == 0 or step == cfg.steps):
            w = (window / wcount).cpu()
            run.log(kind="train", step=step, loss_mean=w.mean().item(), loss=w)
            window.zero_()
            wcount = 0
        if step == check_step and check_step < cfg.steps:
            eval_check = model.eval_loss(u_eval, v_eval)
    _sync(dev)
    train_s = time.perf_counter() - t0
    eval_final = model.eval_loss(u_eval, v_eval)
    if eval_check is None:
        eval_check = eval_final
    rel_drop = (eval_check - eval_final) / eval_check.clamp_min(1e-12)
    res = {
        "eval_loss": eval_final.cpu(),
        "eval_loss_at_check": eval_check.cpu(),
        "rel_drop_last_window": rel_drop.cpu(),  # > ~1% means the instance was still improving
        "check_step": check_step,
        "train_seconds": train_s,
        "steps_per_s": cfg.steps / train_s,
        "instance_steps_per_s": cfg.steps * model.S / train_s,
    }
    if run is not None:
        run.log(kind="eval", step=cfg.steps, eval_loss=res["eval_loss"], eval_loss_at_check=res["eval_loss_at_check"],
                check_step=check_step)
        run.log(kind="timing", train_seconds=train_s, steps_per_s=res["steps_per_s"],
                instance_steps_per_s=res["instance_steps_per_s"], n_instances=model.S, batch_size=cfg.batch_size)
    return res

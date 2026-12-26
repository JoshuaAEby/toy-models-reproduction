"""ReLU-output toy model, x' = ReLU(W^T W x + b), with an instance axis.

Shapes (S = number of independent instances: seeds x sweep points):
    W           (S, n, m)   row i of W[s] is feature i's direction (as in the official notebook)
    b           (S, n)
    importance  (S, n)
    density     (S, n)      probability a feature is non-zero (1 - sparsity)
    x           (S, B, n)

Instances share no parameters, so gradients are independent, and Adam(W) is
elementwise, so the optimiser is too. Things that would couple instances, and are
avoided here: global gradient-norm clipping, LR schedules or early stopping keyed
on the summed loss, and any normalisation across the S axis.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .seeding import generator


class ToyModel(nn.Module):
    def __init__(self, n_features: int, n_hidden: int, importance: torch.Tensor, density: torch.Tensor,
                 init: str = "xavier", init_seeds: list[int] | None = None, notebook_seed: int = 0,
                 device: torch.device | str = "cpu"):
        super().__init__()
        S = importance.shape[0]
        assert importance.shape == (S, n_features) and density.shape == (S, n_features)
        self.n, self.m, self.S = n_features, n_hidden, S
        W = torch.empty(S, n_features, n_hidden)
        if init == "xavier":
            # Per-instance Xavier normal: std = sqrt(2/(n+m)), the same as xavier_normal_ on one (n, m)
            # matrix. Each instance has its own generator, so an instance's init does not depend on how
            # many other instances share the batch.
            assert init_seeds is not None and len(init_seeds) == S
            std = math.sqrt(2.0 / (n_features + n_hidden))
            for s, seed in enumerate(init_seeds):
                W[s] = torch.randn(n_features, n_hidden, generator=generator(seed)) * std
        elif init == "notebook":
            # Exactly the official Colab: xavier_normal_ on the whole (S, n, m) tensor. PyTorch then
            # takes fan_in = n*m and fan_out = S*m, so std = sqrt(2/(m*(n+S))) shrinks as S grows.
            nn.init.xavier_normal_(W, generator=generator(notebook_seed))
        else:
            raise ValueError(f"unknown init {init!r}")
        self.W = nn.Parameter(W.to(device))
        self.b = nn.Parameter(torch.zeros(S, n_features, device=device))
        self.register_buffer("importance", importance.to(device=device, dtype=torch.float32))
        self.register_buffer("density", density.to(device=device, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.bmm(x, self.W)                                   # (S, B, m)
        return torch.relu(torch.bmm(h, self.W.transpose(1, 2)) + self.b[:, None, :])

    @torch.no_grad()
    def sample(self, batch: int, gen: torch.Generator) -> torch.Tensor:
        """x_i ~ U[0,1] with probability density_i, else 0 (as the notebook: rand <= p)."""
        shape = (self.S, batch, self.n)
        dev = self.W.device
        u = torch.rand(shape, generator=gen, device=dev)
        keep = torch.rand(shape, generator=gen, device=dev) <= self.density[:, None, :]
        return torch.where(keep, u, torch.zeros((), device=dev))

    def loss_per_instance(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Importance-weighted squared error, mean over batch and features (as the notebook), shape (S,)."""
        return (self.importance[:, None, :] * (x - out) ** 2).mean(dim=(1, 2))

    @torch.no_grad()
    def eval_loss(self, u: torch.Tensor, v: torch.Tensor, chunk: int = 512) -> torch.Tensor:
        """Loss on a fixed eval batch. u, v: (B_eval, n) uniforms shared by all instances; feature i is
        on where v <= density_i. Instances with the same density therefore see identical eval data, so
        seed-to-seed differences are not eval noise."""
        out = torch.empty(self.S, device=self.W.device)
        u, v = u.to(self.W.device), v.to(self.W.device)
        for a in range(0, self.S, chunk):
            sl = slice(a, min(a + chunk, self.S))
            x = torch.where(v[None] <= self.density[sl, None, :], u[None], torch.zeros((), device=u.device))
            h = torch.bmm(x, self.W[sl])
            y = torch.relu(torch.bmm(h, self.W[sl].transpose(1, 2)) + self.b[sl, None, :])
            out[sl] = (self.importance[sl, None, :] * (x - y) ** 2).mean(dim=(1, 2))
        return out

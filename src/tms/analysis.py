"""Quantities used in the TMS figures."""
from __future__ import annotations

import torch

REGIONS = ("not_learned", "superposition", "dedicated", "other")


def feature_norms(W: torch.Tensor) -> torch.Tensor:
    """||W_i|| for every feature: (S, n)."""
    return W.norm(dim=-1)


def gram(W: torch.Tensor) -> torch.Tensor:
    """W W^T per instance (the paper's W^T W with features as columns): (S, n, n)."""
    return W @ W.transpose(-1, -2)


def superposition_score(W: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """sum_{j != i} (W_i_hat . W_j)^2: 0 if feature i is orthogonal to all others, (S, n)."""
    G = gram(W)
    norms = feature_norms(W).clamp_min(eps)
    proj = G / norms[..., :, None]                 # row i: W_i_hat . W_j
    proj = proj - torch.diag_embed(torch.diagonal(proj, dim1=-2, dim2=-1))
    return (proj ** 2).sum(dim=-1)


def n_represented(W: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (feature_norms(W) > threshold).sum(dim=-1)


def n2m1_region(W: torch.Tensor, threshold: float = 0.5) -> list[str]:
    """Label n=2, m=1 instances (W shape (S, 2, 1)) by where feature 2 ("extra") ended up.

    not_learned:   ||W_2|| <= thr
    dedicated:     ||W_2|| > thr and ||W_1|| <= thr   (feature 2 gets the dimension)
    superposition: both > thr and antipodal (W_1 . W_2 < 0)
    other:         both > thr, same sign (not expected)
    The paper states no threshold; 0.5 is our choice, and the norms are saved so it can be changed.
    """
    assert W.shape[-2:] == (2, 1)
    w1, w2 = W[:, 0, 0], W[:, 1, 0]
    out = []
    for a, c in zip(w1.tolist(), w2.tolist()):
        if abs(c) <= threshold:
            out.append("not_learned")
        elif abs(a) <= threshold:
            out.append("dedicated")
        elif a * c < 0:
            out.append("superposition")
        else:
            out.append("other")
    return out

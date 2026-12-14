"""Output heads and shared building blocks.

``OutputHead`` maps features to K targets in *model space* (target × scale). Per-target constraints:
nonnegative targets (e.g. strain_rms) use softplus; signed targets are unconstrained. With
``probabilistic=True`` it also returns a variance per target, parameterised as softplus(raw) + min_var
(numerically stable, strictly positive).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from simxrd_ml.data.schema import TargetSpec


class OutputHead(nn.Module):
    def __init__(self, in_dim: int, targets: list[TargetSpec], probabilistic: bool = False, min_var: float = 1e-6,
                 constrain: bool = True):
        super().__init__()
        self.targets = targets
        k = len(targets)
        self.probabilistic = probabilistic
        self.mean = nn.Linear(in_dim, k)
        self.var = nn.Linear(in_dim, k) if probabilistic else None
        self.min_var = min_var
        nonneg = [t.constraint == "nonnegative" and constrain for t in targets]
        self.register_buffer("nonneg", torch.tensor(nonneg, dtype=torch.bool), persistent=False)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        m = self.mean(h)
        m = torch.where(self.nonneg, F.softplus(m), m)
        out = {"pred": m}
        if self.var is not None:
            out["var"] = F.softplus(self.var(h)) + self.min_var
        return out


def mlp(dims: list[int], dropout: float = 0.0, act=nn.GELU, final_act: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or final_act:
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class AttentionPool(nn.Module):
    """Learned-query attention pooling over tokens with an optional validity mask (True = valid)."""

    def __init__(self, dim: int, n_heads: int = 1):
        super().__init__()
        self.n_heads = n_heads
        self.key = nn.Linear(dim, dim, bias=False)
        self.score = nn.Linear(dim, n_heads)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        s = self.score(torch.tanh(self.key(x)))  # (B, T, H)
        if valid is not None:
            v = valid if valid.dim() == 2 else valid.unsqueeze(0).expand(x.shape[0], -1)
            s = s.masked_fill(~v.unsqueeze(-1), float("-inf"))
        w = torch.softmax(s, dim=1)  # (B, T, H)
        pooled = torch.einsum("bth,btd->bhd", w, x)
        return pooled.reshape(x.shape[0], -1)


def comparative_features(a: torch.Tensor, b: torch.Tensor, ops: tuple[str, ...]) -> torch.Tensor:
    """Concatenate comparisons of reference ``a`` and perturbed ``b`` along the last dim."""
    feats = []
    for op in ops:
        if op == "concat":
            feats += [a, b]
        elif op == "ref":
            feats.append(a)
        elif op == "pert":
            feats.append(b)
        elif op == "diff":
            feats.append(b - a)
        elif op == "absdiff":
            feats.append((b - a).abs())
        elif op == "prod":
            feats.append(a * b)
        else:
            raise ValueError(f"Unknown comparative op '{op}'")
    return torch.cat(feats, dim=-1)


def n_comparative(ops: tuple[str, ...]) -> int:
    return sum(2 if op == "concat" else 1 for op in ops)

"""Configurable, batched XRD preprocessing for pretrained-encoder inputs.

Order of operations (fixed and tested):

1. nonfinite policy on raw intensities (raise | zero)
2. optional wavelength conversion of the *source coordinates* (d-spacing preserving) + optional LP re-weight
3. resample source -> destination grid (linear | pchip), producing an ``observed`` mask
4. per-pattern maximum normalization over the **observed** bins to ``target_max`` (pretrained data used
   max = 1). All-zero / constant-zero patterns map to all zeros and are flagged.
5. fill unobserved bins (``fill_space='raw'``: value in max-normalized intensity units, default 0.0;
   ``'normalized'``: value written after z-scoring, e.g. 0.0 = training mean)
6. global z-score ``(x - mean) / (std + eps)`` with the checkpoint's ``xrd_norm_stats.json``

Linear resampling runs on any torch device via precomputed gather indices and weights. PCHIP runs on CPU
through SciPy (use it to build caches, not inside GPU training loops).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from simxrd_ml.preprocessing.grid import (
    AngularGrid,
    convert_wavelength,
    coverage_mask,
    lorentz_polarization,
    resample_pattern,
    validate_coordinates,
)
from simxrd_ml.utils.io import stable_hash

ZSCORE_EPS = 1e-8  # matches upstream train.py: (x - mean) / (std + 1e-8)


@dataclass
class PreprocessConfig:
    src_grid: AngularGrid
    dst_grid: AngularGrid
    method: str = "linear"
    fill_value: float = 0.0
    fill_space: str = "raw"  # raw | normalized
    max_normalize: bool = True
    target_max: float = 1.0
    zscore_mean: float | None = None
    zscore_std: float | None = None
    nonfinite: str = "raise"
    wavelength_src: float | None = None
    wavelength_dst: float | None = None
    lp_correction: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["src_grid"] = self.src_grid.to_dict()
        d["dst_grid"] = self.dst_grid.to_dict()
        return d

    def hash(self) -> str:
        return stable_hash(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> PreprocessConfig:
        d = dict(d)
        for k in ("src_grid", "dst_grid"):
            g = d[k]
            d[k] = g if isinstance(g, AngularGrid) else AngularGrid(float(g["start"]), float(g["step"]), int(g["n"]))
        return cls(**d)


def _effective_source(cfg: PreprocessConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (effective src coords, kept src indices, per-bin intensity weight)."""
    x = cfg.src_grid.values
    keep = np.arange(x.size)
    w = np.ones(x.size)
    if cfg.wavelength_src is not None and cfg.wavelength_dst is not None and cfg.wavelength_src != cfg.wavelength_dst:
        x_new, idx = convert_wavelength(x, np.arange(x.size, dtype=np.float64), cfg.wavelength_src, cfg.wavelength_dst)
        keep = idx.astype(np.int64)
        if cfg.lp_correction:
            w = lorentz_polarization(x_new) / lorentz_polarization(x[keep])
        else:
            w = np.ones(keep.size)
        x = x_new
    return validate_coordinates(x), keep, w


def preprocess_numpy(y: np.ndarray, cfg: PreprocessConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference (float64, CPU) implementation. Returns (x_norm, observed_mask, zero_pattern_flag)."""
    y = np.asarray(y, dtype=np.float64)
    squeeze = y.ndim == 1
    y = np.atleast_2d(y)
    if y.shape[-1] != cfg.src_grid.n:
        raise ValueError(f"Expected {cfg.src_grid.n} source bins, got {y.shape[-1]}")
    if not np.all(np.isfinite(y)):
        if cfg.nonfinite == "raise":
            raise ValueError("Input patterns contain nonfinite values")
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    xs, keep, w = _effective_source(cfg)
    ys = y[:, keep] * w
    out, mask = resample_pattern(ys, xs, cfg.dst_grid.values, method=cfg.method, fill_value=0.0)
    zero_flag = np.zeros(out.shape[0], dtype=bool)
    if cfg.max_normalize:
        m = out[:, mask].max(axis=1) if mask.any() else np.zeros(out.shape[0])
        zero_flag = ~(m > 0)
        scale = np.where(zero_flag, 0.0, cfg.target_max / np.where(zero_flag, 1.0, m))
        out = out * scale[:, None]
    if cfg.fill_space == "raw":
        out[:, ~mask] = cfg.fill_value
    if cfg.zscore_mean is not None:
        out = (out - cfg.zscore_mean) / (cfg.zscore_std + ZSCORE_EPS)
    if cfg.fill_space == "normalized":
        out[:, ~mask] = cfg.fill_value
    elif cfg.fill_space != "raw":
        raise ValueError(f"Unknown fill_space '{cfg.fill_space}'")
    if squeeze:
        return out[0], mask, zero_flag[0]
    return out, mask, zero_flag


class XRDPreprocessor(nn.Module):
    """Torch implementation of :func:`preprocess_numpy` (linear method) for batched device execution.

    forward(y: (B, n_src) or (B, 1, n_src)) -> (x: (B, 1, n_dst) float32, observed: (n_dst,) bool)
    """

    def __init__(self, cfg: PreprocessConfig):
        super().__init__()
        self.cfg = cfg
        xs, keep, w = _effective_source(cfg)
        dst = cfg.dst_grid.values
        mask = coverage_mask(xs, dst)
        xq = np.clip(dst, xs[0], xs[-1])
        hi = np.clip(np.searchsorted(xs, xq, side="right"), 1, xs.size - 1)
        lo = hi - 1
        t = (xq - xs[lo]) / (xs[hi] - xs[lo])
        t = np.clip(t, 0.0, 1.0)
        self.register_buffer("keep", torch.as_tensor(keep, dtype=torch.long), persistent=False)
        self.register_buffer("bin_weight", torch.as_tensor(w, dtype=torch.float32), persistent=False)
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.long), persistent=False)
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.long), persistent=False)
        self.register_buffer("t", torch.as_tensor(t, dtype=torch.float32), persistent=False)
        self.register_buffer("observed", torch.as_tensor(mask, dtype=torch.bool), persistent=False)
        self.identity = bool(
            keep.size == dst.size
            and np.allclose(xs, dst, rtol=0, atol=1e-9 * max(1.0, abs(dst).max()))
            and np.all(w == 1)
        )

    @property
    def n_dst(self) -> int:
        return self.cfg.dst_grid.n

    def forward(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        if y.dim() == 3:
            y = y[:, 0]
        if y.shape[-1] != cfg.src_grid.n:
            raise ValueError(f"Expected {cfg.src_grid.n} source bins, got {y.shape[-1]}")
        if cfg.method != "linear":
            out, mask, _ = preprocess_numpy(y.detach().cpu().double().numpy(), cfg)
            return torch.as_tensor(out, dtype=torch.float32, device=y.device).unsqueeze(1), self.observed
        y = y.to(torch.float32)
        if not torch.isfinite(y).all():
            if cfg.nonfinite == "raise":
                raise ValueError("Input patterns contain nonfinite values")
            y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        if self.identity:
            out = y.clone()
        else:
            ys = y.index_select(-1, self.keep) * self.bin_weight
            out = ys.index_select(-1, self.lo) * (1 - self.t) + ys.index_select(-1, self.hi) * self.t
            out = out * self.observed  # zero unobserved before normalization
        obs = self.observed
        if cfg.max_normalize:
            m = out.masked_fill(~obs, float("-inf")).amax(dim=-1, keepdim=True)
            ok = m > 0
            out = torch.where(ok, out * (cfg.target_max / torch.where(ok, m, torch.ones_like(m))), torch.zeros_like(out))
        if cfg.fill_space == "raw":
            out = out.masked_fill(~obs, cfg.fill_value)
        if cfg.zscore_mean is not None:
            out = (out - cfg.zscore_mean) / (cfg.zscore_std + ZSCORE_EPS)
        if cfg.fill_space == "normalized":
            out = out.masked_fill(~obs, cfg.fill_value)
        return out.unsqueeze(1), obs


def token_coverage(observed: torch.Tensor, window: int, stride: int) -> torch.Tensor:
    """Fraction of observed bins in each tokenizer window: (num_windows,) float."""
    obs = observed.float().view(1, 1, -1)
    return obs.unfold(-1, window, stride).mean(-1).view(-1)

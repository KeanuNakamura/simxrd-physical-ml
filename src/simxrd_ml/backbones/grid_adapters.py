"""Diffraction-grid adaptation front-ends for the pretrained XRD transformer.

The pretrained tokenizer defines **physical** tokens: token k covers the 50 fine samples
2θ = 5° + 0.01°·(25k + j), j = 0..49 (width 0.50°, stride 0.25°) and carries the fixed sinusoidal
positional row k. Everything after the tokenizer (4-head tokenizer attention, 12 transformer blocks,
output-token pooling) has no sequence-length-dependent parameters, so it accepts any subset of tokens as
long as each token keeps its *physical* positional row.

Front-ends (all output position-encoded local tokens ``local_pe`` (B, T, D) plus per-token metadata):

G-A ``full_grid``      resample the observed pattern onto the full 5–89.99° / 0.01° grid, fill unobserved
                       bins (default: zero intensity in max-normalized units, i.e. z = -mean/std), keep
                       all 339 tokens. Exactly the upstream forward on the filled pattern.
G-B ``observed_range`` same physical windows, but keep only tokens whose 50 samples are all inside the
                       observed range (278 tokens for 10–79.98°); each keeps its original PE row k. No
                       fill values enter the model.
G-C ``coverage_mask``  keep all tokens (fill partial/unobserved samples) but mask tokens with coverage below
                       ``min_coverage`` as attention keys in tokenizer attention, all blocks and pooling.
                       Optional learned ``missing_embedding`` added to partially covered tokens (zero init
                       ⇒ identical to the pretrained computation at initialization) distinguishes
                       "missing" from "zero intensity". For min_coverage=1 the kept-token outputs equal G-B.
G-D ``native``         tokenizer on the native 0.02° grid: each 0.50° window is 26 native samples; the
                       original first local-MLP layer W (512×50) is folded with the exact linear
                       interpolation operator U_p (50×26, parity p of the window start) into W·U_p. At
                       initialization this reproduces G-B exactly without any resampling step; the folded
                       weights can then be fine-tuned. ``native_stride='nonoverlap'`` keeps only even k
                       (0.50° stride, half the tokens). ``native_init='random'`` is the control.
G-D0 ``naive_native``  NEGATIVE CONTROL: original 50-sample tokenizer applied directly to 0.02° samples:
                       physical window doubles to 1.0° (stride 0.5°) and PE rows no longer match angles.
G-E ``WindowSampler``  the general mechanism behind G-A/B/C: physical windows are resampled from an
                       *arbitrary* source grid (any start/step/range, optional wavelength conversion via
                       d-spacing), so any diffraction grid maps onto the same physical tokens.

Interpolation never creates information: tokens inside the observed range only see interpolated
production samples; the unobserved 5–10° and 80–90° regions are either filled (G-A), dropped (G-B, G-D) or
masked (G-C).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from simxrd_ml.backbones.encoder import PretrainedXRDEncoder
from simxrd_ml.preprocessing.grid import CU_KA_PYMATGEN, PRETRAINED_GRID, AngularGrid
from simxrd_ml.preprocessing.pipeline import ZSCORE_EPS

METHODS = ("full_grid", "observed_range", "coverage_mask", "native", "naive_native")
GRID_METHOD_ALIASES = {"G-A": "full_grid", "G-B": "observed_range", "G-C": "coverage_mask", "G-D": "native",
                       "G-D0": "naive_native"}


@dataclass
class GridAdapterConfig:
    method: str = "full_grid"
    min_coverage: float = 1.0  # coverage_mask / observed_range token keep threshold
    fill_raw: float = 0.0  # fill in max-normalized intensity units (0 = "no intensity")
    missing_embedding: bool = False  # coverage_mask: learned embedding for partially covered tokens
    native_init: str = "fold"  # fold | random
    native_stride: str = "original"  # original (0.25°) | nonoverlap (0.50°)
    wavelength_src: float = CU_KA_PYMATGEN
    wavelength_model: float = CU_KA_PYMATGEN
    max_normalize: bool = True
    target_max: float = 1.0
    nonfinite: str = "raise"

    def __post_init__(self) -> None:
        self.method = GRID_METHOD_ALIASES.get(self.method, self.method)
        if self.method not in METHODS:
            raise ValueError(f"Unknown grid adapter method {self.method}; options {METHODS}")

    def to_dict(self) -> dict:
        return asdict(self)


class SourceNormalizer(nn.Module):
    """Per-pattern max-normalization (over the observed native bins) and the checkpoint z-score."""

    def __init__(self, mean: float, std: float, max_normalize: bool = True, target_max: float = 1.0,
                 nonfinite: str = "raise"):
        super().__init__()
        self.mean, self.std = float(mean), float(std)
        self.max_normalize, self.target_max, self.nonfinite = max_normalize, target_max, nonfinite

    def zfill(self, raw: float) -> float:
        return (raw - self.mean) / (self.std + ZSCORE_EPS)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if y.dim() == 3:
            y = y[:, 0]
        y = y.to(torch.float32)
        if not torch.isfinite(y).all():
            if self.nonfinite == "raise":
                raise ValueError("Input patterns contain nonfinite values")
            y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        if self.max_normalize:
            m = y.amax(dim=-1, keepdim=True)
            ok = m > 0
            y = torch.where(ok, y * (self.target_max / torch.where(ok, m, torch.ones_like(m))), torch.zeros_like(y))
        return (y - self.mean) / (self.std + ZSCORE_EPS)


def pretrained_window_angles(spec, grid: AngularGrid = PRETRAINED_GRID) -> np.ndarray:
    """(num_windows, window) array of fine-sample 2θ angles (degrees) of every pretrained token."""
    k = np.arange(spec.num_windows)[:, None]
    j = np.arange(spec.window_size)[None, :]
    return grid.start + grid.step * (spec.stride * k + j)


def _map_angles_to_source_wavelength(tt_model: np.ndarray, lam_model: float, lam_src: float) -> np.ndarray:
    """2θ at the model wavelength -> 2θ with the same d-spacing at the source wavelength (NaN if unreachable)."""
    if lam_model == lam_src:
        return tt_model
    s = np.sin(np.deg2rad(tt_model) / 2.0) * (lam_src / lam_model)
    out = np.full_like(s, np.nan)
    ok = np.abs(s) <= 1
    out[ok] = np.rad2deg(2.0 * np.arcsin(s[ok]))
    return out


class WindowSampler(nn.Module):
    """G-E: physical tokenizer windows sampled (linear interpolation) from an arbitrary source grid.

    Produces windows (B, T, window) in z-space, plus per-token coverage in [0, 1] (fraction of window samples
    inside the source range). Selects which of the pretrained tokens to keep.
    """

    def __init__(self, spec, src_x: np.ndarray, keep: str, min_coverage: float, z_fill: float,
                 lam_src: float, lam_model: float):
        super().__init__()
        src_x = np.asarray(src_x, dtype=np.float64)
        if np.any(np.diff(src_x) <= 0):
            raise ValueError("Source coordinates must be strictly increasing")
        ang = _map_angles_to_source_wavelength(pretrained_window_angles(spec), lam_model, lam_src)
        tol = 1e-9 * max(1.0, abs(src_x[-1]))
        valid = np.isfinite(ang) & (ang >= src_x[0] - tol) & (ang <= src_x[-1] + tol)
        coverage = valid.mean(axis=1)
        if keep == "all":
            token_idx = np.arange(spec.num_windows)
        elif keep == "covered":
            token_idx = np.nonzero(coverage >= min_coverage - 1e-12)[0]
        else:
            raise ValueError(keep)
        if token_idx.size == 0:
            raise ValueError("No pretrained token overlaps the source angular range")
        a = np.where(valid, ang, src_x[0])[token_idx]
        a = np.clip(a, src_x[0], src_x[-1])
        hi = np.clip(np.searchsorted(src_x, a, side="right"), 1, src_x.size - 1)
        lo = hi - 1
        t = np.clip((a - src_x[lo]) / (src_x[hi] - src_x[lo]), 0.0, 1.0)
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.long), persistent=False)
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.long), persistent=False)
        self.register_buffer("t", torch.as_tensor(t, dtype=torch.float32), persistent=False)
        self.register_buffer("valid", torch.as_tensor(valid[token_idx], dtype=torch.bool), persistent=False)
        self.register_buffer("token_idx", torch.as_tensor(token_idx, dtype=torch.long), persistent=False)
        self.register_buffer("coverage", torch.as_tensor(coverage[token_idx], dtype=torch.float32), persistent=False)
        self.z_fill = float(z_fill)
        self.n_src = src_x.size

    def forward(self, xz: torch.Tensor) -> torch.Tensor:
        B = xz.shape[0]
        T, W = self.lo.shape
        lo = xz.index_select(1, self.lo.reshape(-1)).view(B, T, W)
        hi = xz.index_select(1, self.hi.reshape(-1)).view(B, T, W)
        win = lo + (hi - lo) * self.t
        return win.masked_fill(~self.valid, self.z_fill)


def interpolation_fold_operators(src_step_ratio: int = 2, window: int = 50) -> tuple[np.ndarray, int]:
    """Exact linear-interpolation operators U_p (window × n_native) for windows starting at native phase p.

    With fine step = native_step / r, fine sample j of a window whose first sample has native fractional
    index m + p/r equals Σ_i U_p[j, i] x[m + i].
    """
    r = src_step_ratio
    n_native = (r - 1 + window - 1) // r + 2
    ops = np.zeros((r, window, n_native))
    for p in range(r):
        for j in range(window):
            f = (p + j) / r
            lo = int(math.floor(f))
            t = f - lo
            ops[p, j, lo] += 1 - t
            if t > 0:
                ops[p, j, lo + 1] += t
    used = int(np.max(np.nonzero(ops.sum(axis=(0, 1)))[0])) + 1
    return ops[:, :, :used], used


class NativeLocalTokenizer(nn.Module):
    """G-D: tokenizer windows taken directly from the native grid with folded (or random) first layer."""

    def __init__(self, encoder: PretrainedXRDEncoder, src_grid: AngularGrid, stride_mode: str = "original",
                 init: str = "fold", seed: int = 0):
        super().__init__()
        spec = encoder.spec
        fine = PRETRAINED_GRID
        r_float = src_grid.step / fine.step
        r = int(round(r_float))
        if abs(r_float - r) > 1e-6 or r < 1:
            raise ValueError(f"Native tokenizer needs native step = integer × {fine.step}; got {src_grid.step}")
        off = (src_grid.start - fine.start) / fine.step
        if abs(off - round(off)) > 1e-6:
            raise ValueError("Native grid must be aligned with the pretrained 0.01° lattice")
        off = int(round(off))
        ops, n_native = interpolation_fold_operators(r, spec.window_size)
        tokens, starts, phases = [], [], []
        for k in range(spec.num_windows):
            if stride_mode == "nonoverlap" and k % 2:
                continue
            s0 = spec.stride * k - off  # fine index relative to native start
            if s0 < 0:
                continue
            m, p = divmod(s0, r)
            if m + n_native > src_grid.n:
                continue
            tokens.append(k)
            starts.append(m)
            phases.append(p)
        if not tokens:
            raise ValueError("No full native window inside the source grid")
        idx = np.asarray(starts)[:, None] + np.arange(n_native)[None, :]
        self.register_buffer("gather_idx", torch.as_tensor(idx, dtype=torch.long), persistent=False)
        self.register_buffer("phase", torch.as_tensor(phases, dtype=torch.long), persistent=False)
        self.register_buffer("token_idx", torch.as_tensor(tokens, dtype=torch.long), persistent=False)
        self.register_buffer("coverage", torch.ones(len(tokens)), persistent=False)
        lin0: nn.Linear = encoder.model.tokenizer.local_processor[0]
        W = lin0.weight.detach().double().cpu().numpy()  # (H, window)
        if init == "fold":
            folded = np.einsum("hj,pjn->phn", W, ops)
            weight = torch.as_tensor(folded, dtype=torch.float32)
            bias = lin0.bias.detach().clone().float()
        elif init == "random":
            g = torch.Generator().manual_seed(seed)
            weight = torch.randn(r, W.shape[0], n_native, generator=g) * 0.02
            bias = torch.zeros(W.shape[0])
        else:
            raise ValueError(init)
        self.weight = nn.Parameter(weight)  # (r, H, n_native): one folded matrix per phase
        self.bias = nn.Parameter(bias)
        self.rest = encoder.model.tokenizer.local_processor[1:]  # shared ReLU + Linear (pretrained)
        self.init, self.stride_mode, self.n_native, self.ratio = init, stride_mode, n_native, r

    def forward(self, xz: torch.Tensor) -> torch.Tensor:
        B = xz.shape[0]
        T, N = self.gather_idx.shape
        win = xz.index_select(1, self.gather_idx.reshape(-1)).view(B, T, N)
        h = None
        for p in range(self.ratio):  # one dense matmul per phase, then select (fast on CPU and GPU)
            hp = win @ self.weight[p].t()
            sel = (self.phase == p).view(1, -1, 1)
            h = hp if h is None else torch.where(sel, hp, h)
        return self.rest(h + self.bias)


class GridAdaptedBackbone(nn.Module):
    """Raw native-grid patterns → pretrained transformer representations via a grid-adaptation front-end.

    encode(y_raw (B, n_src)) returns dict with requested layers plus
      'token_idx' (T,) pretrained token indices kept, 'token_coverage' (T,), 'token_valid' (T,) bool
      (False for tokens masked as keys), 'token_angle' (T,) window-centre 2θ at the model wavelength.
    """

    def __init__(self, encoder: PretrainedXRDEncoder, src_grid: AngularGrid, cfg: GridAdapterConfig,
                 zscore: tuple[float, float]):
        super().__init__()
        self.encoder = encoder
        self.cfg = cfg
        self.src_grid = src_grid
        spec = encoder.spec
        self.normalizer = SourceNormalizer(zscore[0], zscore[1], cfg.max_normalize, cfg.target_max, cfg.nonfinite)
        z_fill = self.normalizer.zfill(cfg.fill_raw)
        self.missing = None
        m = cfg.method
        if m in ("full_grid", "observed_range", "coverage_mask"):
            keep = "covered" if m == "observed_range" else "all"
            self.front = WindowSampler(spec, src_grid.values, keep, cfg.min_coverage, z_fill,
                                       cfg.wavelength_src, cfg.wavelength_model)
            if m == "coverage_mask" and cfg.missing_embedding:
                self.missing = nn.Parameter(torch.zeros(spec.d_model))
        elif m == "native":
            if cfg.wavelength_src != cfg.wavelength_model:
                raise ValueError("native tokenizer requires matching wavelengths; use WindowSampler (G-E)")
            self.front = NativeLocalTokenizer(encoder, src_grid, cfg.native_stride, cfg.native_init)
        elif m == "naive_native":
            self.front = None
        token_idx = self.token_idx
        if m == "coverage_mask":
            valid = self.front.coverage >= cfg.min_coverage - 1e-12
            if not bool(valid.any()):
                raise ValueError("coverage_mask would mask every token")
        else:
            valid = torch.ones(token_idx.numel(), dtype=torch.bool)
        self.register_buffer("token_valid", valid, persistent=False)
        centers = PRETRAINED_GRID.start + PRETRAINED_GRID.step * (spec.stride * token_idx.double() + (spec.window_size - 1) / 2)
        if m == "naive_native":
            centers = src_grid.start + src_grid.step * (spec.stride * token_idx.double() + (spec.window_size - 1) / 2)
        self.register_buffer("token_angle", centers.float(), persistent=False)

    @property
    def token_idx(self) -> torch.Tensor:
        if self.cfg.method == "naive_native":
            n = (self.src_grid.n - self.encoder.spec.window_size) // self.encoder.spec.stride + 1
            return torch.arange(n)
        return self.front.token_idx

    @property
    def num_tokens(self) -> int:
        return int(self.token_idx.numel())

    @property
    def d_model(self) -> int:
        return self.encoder.d_model

    def adapter_parameters(self) -> list[nn.Parameter]:
        """Newly introduced front-end parameters (folded native weights, missing embedding)."""
        ps = []
        if self.cfg.method == "native":
            ps += [self.front.weight, self.front.bias]
        if self.missing is not None:
            ps.append(self.missing)
        return ps

    def set_adapter_trainable(self, flag: bool) -> None:
        for p in self.adapter_parameters():
            p.requires_grad_(flag)

    def local_pe(self, y_raw: torch.Tensor) -> torch.Tensor:
        enc = self.encoder
        tok = enc.model.tokenizer
        xz = self.normalizer(y_raw)
        if self.cfg.method == "naive_native":
            windows = xz.unfold(-1, enc.spec.window_size, enc.spec.stride)
            local = tok.local_processor(windows)
            pe = tok.pos_encoding[: local.shape[1]]
            return local + pe.unsqueeze(0)
        if self.cfg.method == "native":
            local = self.front(xz)
        else:
            local = tok.local_processor(self.front(xz))
        if self.missing is not None:
            local = local + (1.0 - self.front.coverage)[None, :, None] * self.missing
        return local + tok.pos_encoding.index_select(0, self.token_idx).unsqueeze(0)

    def key_mask(self, batch: int) -> torch.Tensor | None:
        if bool(self.token_valid.all()):
            return None
        return (~self.token_valid).unsqueeze(0).expand(batch, -1)

    def encode(self, y_raw: torch.Tensor, layers=("pooled",), stop_early: bool = True) -> dict[str, torch.Tensor]:
        lp = self.local_pe(y_raw)
        out = self.encoder.forward_features(None, layers, token_mask=self.key_mask(lp.shape[0]),
                                            stop_early=stop_early, local_pe=lp)
        out["token_valid"] = self.token_valid
        out["token_angle"] = self.token_angle
        return out

    def describe(self) -> dict:
        n_adapter = sum(p.numel() for p in self.adapter_parameters())
        return {
            "method": self.cfg.method,
            "config": self.cfg.to_dict(),
            "src_grid": self.src_grid.to_dict(),
            "num_tokens": self.num_tokens,
            "num_valid_tokens": int(self.token_valid.sum()),
            "angle_range_deg": [float(self.token_angle.min()), float(self.token_angle.max())],
            "adapter_params": n_adapter,
        }

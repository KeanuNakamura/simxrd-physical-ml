"""Physically motivated input corruptions for robustness evaluation and training-time augmentation.

Every corruption acts on a batch dict (``ideal`` = reference stick pattern, ``perturbed`` = measured pattern,
both (B, N) on a uniform 2θ grid) and returns a new dict; labels are never changed. Spec format (YAML friendly):

    {kind: noise, level: 1.0}                 # fixed severity
    {kind: zero_shift, level: [0.0, 0.05], signed: true, prob: 0.5}   # per-sample uniform severity, random sign

Reference side (how good must the reference be?)
    ref_drop       level = probability that a reflection is missing from the reference (strongest is kept)
    ref_intensity  level = sigma of a log-normal factor per reflection (texture / wrong structure factors)
    ref_jitter     level = sigma (deg 2θ) of an independent position error per reflection
    ref_scale      level = relative lattice-parameter error of the reference, d -> d (1 + level) (e.g. a DFT cell)
    ref_extra      level = number of spurious reflections added to the reference
    ref_swap       reference of another sample in the batch (level ignored): the reference carries no information
Measured side (what a diffractometer adds)
    noise          level = Gaussian noise sigma in % of the pattern maximum
    poisson        level = counts at the pattern maximum (shot noise)
    background     level = amplitude of a smooth background in % of the pattern maximum
    zero_shift     level = 2θ zero offset in degrees (instrument misalignment / sample displacement)
    broaden        level = sigma (deg 2θ) of an extra Gaussian broadening
    impurity       level = height of three extra peaks in % of the pattern maximum
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

REFERENCE_KINDS = ("ref_drop", "ref_intensity", "ref_jitter", "ref_scale", "ref_extra", "ref_swap")
MEASURED_KINDS = ("noise", "poisson", "background", "zero_shift", "broaden", "impurity")
KINDS = REFERENCE_KINDS + MEASURED_KINDS


def _rand(shape, gen, device):
    return torch.rand(shape, generator=gen, device=device)


def _randn(shape, gen, device):
    return torch.randn(shape, generator=gen, device=device)


def _levels(spec: dict, b: int, gen, device) -> torch.Tensor:
    lv = spec.get("level", 0.0)
    if isinstance(lv, (list, tuple)):
        lo, hi = float(lv[0]), float(lv[1])
        out = lo + (hi - lo) * _rand((b,), gen, device)
    else:
        out = torch.full((b,), float(lv), device=device)
    if spec.get("signed", False):
        out = out * (torch.randint(0, 2, (b,), generator=gen, device=device) * 2 - 1)
    return out


def _move_sticks(x: torch.Tensor, new_index_fn) -> torch.Tensor:
    """Move every non-zero bin of x (B, N) to the bin returned by new_index_fn(batch_idx, bin_idx)."""
    bi, ki = x.nonzero(as_tuple=True)
    out = torch.zeros_like(x)
    if bi.numel():
        nk = new_index_fn(bi, ki).round().long().clamp(0, x.shape[1] - 1)
        out.index_put_((bi, nk), x[bi, ki], accumulate=True)
    return out


def _shift_rows(y: torch.Tensor, shift_bins: torch.Tensor) -> torch.Tensor:
    """y[b, k] -> y[b, k - shift_bins[b]] by linear interpolation (edge values held)."""
    n = y.shape[1]
    pos = (torch.arange(n, device=y.device, dtype=y.dtype).unsqueeze(0) - shift_bins.unsqueeze(1)).clamp(0, n - 1)
    i0 = pos.floor().clamp(max=n - 2).long()
    f = pos - i0
    return y.gather(1, i0) * (1 - f) + y.gather(1, i0 + 1) * f


def _gauss_rows(y: torch.Tensor, sigma_bins: torch.Tensor) -> torch.Tensor:
    out = y.clone()
    for s in torch.unique(sigma_bins):
        if float(s) <= 0:
            continue
        r = max(1, int(round(4 * float(s))))
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=y.device, dtype=y.dtype) / s) ** 2)
        m = sigma_bins == s
        out[m] = F.conv1d(F.pad(y[m].unsqueeze(1), (r, r), mode="replicate"), (k / k.sum()).view(1, 1, -1)).squeeze(1)
    return out


def apply_corruption(batch: dict, spec: dict, start: float, step: float, gen: torch.Generator | None = None) -> dict:
    kind = spec["kind"]
    if kind not in KINDS:
        raise KeyError(f"Unknown corruption {kind!r}; options: {KINDS}")
    out = dict(batch)
    ideal, pert = batch["ideal"].float(), batch["perturbed"].float()
    b, n = pert.shape
    dev = pert.device
    lv = _levels(spec, b, gen, dev)
    prob = float(spec.get("prob", 1.0))
    apply = _rand((b,), gen, dev) < prob if prob < 1.0 else torch.ones(b, dtype=torch.bool, device=dev)
    pmax = pert.amax(1, keepdim=True).clamp_min(1e-12)

    if kind == "ref_drop":
        keep = _rand(ideal.shape, gen, dev) >= lv.unsqueeze(1)
        keep.scatter_(1, ideal.argmax(1, keepdim=True), True)
        new_i, new_p = ideal * keep, pert
    elif kind == "ref_intensity":
        new_i, new_p = ideal * torch.exp(lv.unsqueeze(1) * _randn(ideal.shape, gen, dev)), pert
    elif kind == "ref_jitter":
        noise = _randn(ideal.shape, gen, dev)
        new_i = _move_sticks(ideal, lambda bi, ki: ki + noise[bi, ki] * lv[bi] / step)
        new_p = pert
    elif kind == "ref_scale":
        def moved(bi, ki):
            th = torch.deg2rad((start + step * ki.float()) / 2)
            th2 = torch.asin((torch.sin(th) / (1 + lv[bi])).clamp(-1, 1))
            return (2 * torch.rad2deg(th2) - start) / step
        new_i, new_p = _move_sticks(ideal, moved), pert
    elif kind == "ref_extra":
        new_i = ideal.clone()
        k = int(round(float(lv.abs().max())))
        if k > 0:
            pos = torch.randint(0, n, (b, k), generator=gen, device=dev)
            amp = (5 + 45 * _rand((b, k), gen, dev)) / 100 * ideal.amax(1, keepdim=True)
            amp = amp * (torch.arange(k, device=dev).unsqueeze(0) < lv.abs().round().unsqueeze(1))
            new_i.scatter_add_(1, pos, amp)
        new_p = pert
    elif kind == "ref_swap":
        # half a batch away: rows are sorted by structure, so a roll by one would mostly keep the same structure
        new_i, new_p = ideal.roll(max(1, b // 2), 0), pert
    elif kind == "noise":
        new_i = ideal
        new_p = (pert + lv.unsqueeze(1) / 100 * pmax * _randn(pert.shape, gen, dev)).clamp_min(0)
    elif kind == "poisson":
        new_i = ideal
        counts = lv.clamp_min(1.0).unsqueeze(1)
        lam = (pert / pmax * counts).clamp_min(0)
        # Gaussian approximation for large rates keeps the generator device-independent
        samp = torch.where(lam > 50, lam + lam.sqrt() * _randn(pert.shape, gen, dev),
                           torch.poisson(lam.clamp(max=50), generator=gen))
        new_p = samp.clamp_min(0) / counts * pmax
    elif kind == "background":
        new_i = ideal
        x = torch.linspace(0, 1, n, device=dev).unsqueeze(0)
        u = _rand((b, 5), gen, dev)
        bg = u[:, :1] + u[:, 1:2] * (1 - x) + 2 * u[:, 2:3] * torch.exp(-0.5 * ((x - u[:, 3:4]) / (0.1 + 0.2 * u[:, 4:5])) ** 2)
        new_p = pert + lv.unsqueeze(1) / 100 * pmax * bg / bg.amax(1, keepdim=True)
    elif kind == "zero_shift":
        new_i, new_p = ideal, _shift_rows(pert, lv / step)
    elif kind == "broaden":
        new_i, new_p = ideal, _gauss_rows(pert, (lv.abs() / step))
    else:  # impurity
        new_i = ideal
        x = torch.arange(n, device=dev, dtype=pert.dtype).view(1, 1, n)
        c = (_rand((b, 3), gen, dev) * (n - 1)).unsqueeze(-1)
        sig = (0.3 / step) / (2 * math.sqrt(2 * math.log(2)))
        peaks = torch.exp(-0.5 * ((x - c) / sig) ** 2).sum(1)
        new_p = pert + lv.unsqueeze(1) / 100 * pmax * peaks

    m = apply.unsqueeze(1)
    out["ideal"] = torch.where(m, new_i, ideal)
    out["perturbed"] = torch.where(m, new_p, pert)
    return out


def apply_corruptions(batch: dict, specs, start: float, step: float, gen: torch.Generator | None = None) -> dict:
    for spec in specs or ():
        batch = apply_corruption(batch, spec, start, step, gen)
    return batch

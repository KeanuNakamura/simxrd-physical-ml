"""Indexed whole-pattern lattice refinement: render the reference's reflections at a trial deformation, convolve with an
empirical instrument profile, score against the measured pattern, search over the axis strains.

Used by ``scripts/physics_lattice_refine.py`` (interpretable baseline) and ``scripts/propose_refine_bench.py``
(network proposes, refinement polishes). No strain label is fitted anywhere in this module."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from simxrd_ml.physics.reflections import CU_KA, cell_params, load_reference_crystals

DEFAULTS = SimpleNamespace(max_strain=0.012, coarse_points=25, fine_points=9, levels=4, restarts=4, chunk=1024,
                           init_half=2e-3)

START, STEP, NBINS = 10.0, 0.02, 3500


def calibrate_profile(root, structures, band_deg, half_deg, device):
    """Empirical instrument profile from unstrained **training** patterns (a standard-sample calibration).

    For isolated strong reference peaks the perturbed pattern around the stick position is averaged per 2-theta band.
    Returns kernels (B, 2H+1), each summing to 1, on the pattern grid; offset 0 is the stick position, so the
    asymmetry and the shift of the simulated instrument are part of the kernel."""
    sa = pd.read_csv(root / "samples.csv")
    tr = sa[(sa["split"] == "train") & (sa["strain_rms"] == 0)]
    L0 = np.load(root / "lattice_before.npy", mmap_mode="r")
    Y = np.load(root / "perturbed_xrd.npy", mmap_mode="r")
    crystals = load_reference_crystals(structures, {int(r.structure_index): np.asarray(L0[int(r.xrd_row)])
                                                    for r in tr.itertuples()})
    H = int(round(half_deg / STEP))
    nb = int(np.ceil((NBINS * STEP) / band_deg))
    acc, cnt = np.zeros((nb, 2 * H + 1)), np.zeros(nb)
    for r in tr.itertuples():
        c = crystals.get(int(r.structure_index))
        if c is None:
            continue
        y = np.asarray(Y[int(r.xrd_row)])
        tt, inten = c.two_theta, c.intensity
        for k in range(len(tt)):
            others = (np.abs(tt - tt[k]) < 2 * half_deg) & (np.arange(len(tt)) != k) & (inten > 0.01 * inten[k])
            pos = (tt[k] - START) / STEP
            if inten[k] < 10 or others.any() or pos < H + 1 or pos > NBINS - H - 2:
                continue
            w = np.interp(pos + np.arange(-H, H + 1), np.arange(NBINS), y)
            if w.sum() <= 0:
                continue
            b = min(int((tt[k] - START) / band_deg), nb - 1)
            acc[b] += w / w.sum()
            cnt[b] += 1
    for b in range(nb):  # bands without isolated peaks borrow the nearest calibrated band
        if cnt[b] == 0:
            acc[b] = acc[min((j for j in range(nb) if cnt[j] > 0), key=lambda j: abs(j - b))] / 1.0
    acc = np.clip(acc, 0, None)
    acc /= acc.sum(1, keepdims=True)
    return torch.tensor(acc, dtype=torch.float32, device=device), cnt, len(crystals)


def cell_metric(G0, x, device):
    """Metric tensors (N, 3, 3) of the cells x (N, 3 or 6) describes relative to the reference metric G0.

    x holds the v2 target parametrisation minus one: deformed/initial ratios of a, b, c and, when six columns are
    given, of alpha, beta, gamma. Also returns ``valid`` (N,): the three angles form a real cell (positive-definite
    metric)."""
    p = cell_params(G0)
    ln = torch.tensor(p[:3], device=device) * (1 + x[:, :3])
    ang = torch.tensor(np.radians(p[3:]), device=device).expand(len(x), 3)
    if x.shape[1] == 6:
        ang = ang * (1 + x[:, 3:])
    cosang = torch.cos(ang)
    G = torch.empty(len(x), 3, 3, dtype=torch.float64, device=device)
    for i in range(3):
        G[:, i, i] = ln[:, i] ** 2
    for (i, j), k in (((1, 2), 0), ((0, 2), 1), ((0, 1), 2)):
        G[:, i, j] = G[:, j, i] = ln[:, i] * ln[:, j] * cosang[:, k]
    ca, cb, cg = cosang.unbind(1)
    vol2 = 1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg
    valid = (vol2 > 1e-6) & (ln > 0).all(1) & (ang > 0).all(1) & (ang < np.pi).all(1)
    return G, valid


def render(hkl, weight, G0, eps, kernels, band_bins, device, zero_shift=None, broaden=None):
    """Patterns (N, NBINS) for trial cells eps (N, 3 or 6; see ``cell_metric``): sticks at the deformed positions,
    each convolved with the instrument kernel of its 2-theta band. Invalid cells give an all-zero pattern.
    Nuisance parameters, one value per trial: zero_shift (N,) moves every reflection by that many degrees 2-theta;
    broaden (N,) convolves the pattern with a Gaussian of that sigma (degrees; the sign is ignored)."""
    G, valid = cell_metric(G0, eps, device)
    G = torch.where(valid[:, None, None], G, torch.eye(3, dtype=torch.float64, device=device))
    inv_d2 = torch.einsum("ri,nij,rj->nr", hkl, torch.linalg.inv(G), hkl)
    s = (CU_KA / 2) * inv_d2.sqrt()
    ok = s < 1
    pos = (2 * torch.rad2deg(torch.asin(s.clamp(max=1 - 1e-9))) - START) / STEP
    if zero_shift is not None:
        pos = pos + zero_shift[:, None] / STEP
    ok &= (pos >= 0) & (pos <= NBINS - 1.001)
    lo = pos.floor().clamp(0, NBINS - 2).long()
    frac = (pos - lo).float()
    w = (weight[None] * ok * valid[:, None]).float()
    B = kernels.shape[0]
    band = (lo // band_bins).clamp(max=B - 1)
    out = torch.zeros(len(eps), B * NBINS, device=device)
    out.scatter_add_(1, band * NBINS + lo, w * (1 - frac))
    out.scatter_add_(1, band * NBINS + lo + 1, w * frac)
    half = kernels.shape[1] // 2
    # conv1d is a correlation: flip so that the kernel's offset axis points along +2-theta
    pat = torch.nn.functional.conv1d(out.view(len(eps), B, NBINS), kernels.flip(1)[:, None], padding=half,
                                     groups=B).sum(1)
    if broaden is not None:  # Gaussian smoothing per trial, as a multiplication in Fourier space
        f = torch.fft.rfftfreq(NBINS, device=device)
        gain = torch.exp(-2 * np.pi**2 * (broaden.float()[:, None] / STEP) ** 2 * f[None] ** 2)
        pat = torch.fft.irfft(torch.fft.rfft(pat, dim=1) * gain, n=NBINS, dim=1)
    return pat


def score(y, model):
    return (model @ y) / (model.norm(dim=1) * y.norm() + 1e-12)


def grid(center, half, n, device):
    ax = torch.linspace(-half, half, n, dtype=torch.float64, device=device)
    g = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    return g + center


def refine(y, c, kernels, band_bins, device, opt, init=None, center=None):
    """Best axis strains for pattern y. opt: namespace with chunk, max_strain, coarse_points, restarts, levels,
    fine_points, init_half. init: None (coarse search over +-max_strain, then local grids around the best
    ``restarts`` maxima) or start points (3,) / (K, 3) (local grids only; the best-scoring result wins).
    center (3,): centre of the coarse search (default zero strain)."""
    hkl = torch.tensor(c.hkl, dtype=torch.float64, device=device)
    weight = torch.tensor(c.weight, dtype=torch.float64, device=device)

    def best(cands, k=1):
        sc = torch.cat([score(y, render(hkl, weight, c.G0, ch, kernels, band_bins, device))
                        for ch in cands.split(opt.chunk)])
        top = sc.topk(k)
        return cands[top.indices], top.values

    if init is not None:  # seeded by other estimators: local refinement around each start, no coarse search
        seeds = torch.as_tensor(np.atleast_2d(init), dtype=torch.float64, device=device)
        step = opt.init_half
    else:
        zero = torch.zeros(1, 3, dtype=torch.float64, device=device)
        if center is not None:
            zero = torch.as_tensor(np.asarray(center), dtype=torch.float64, device=device)[None]
        seeds, _ = best(grid(zero, opt.max_strain, opt.coarse_points, device), opt.restarts)
        step = 2 * opt.max_strain / (opt.coarse_points - 1)
    results = []
    for s in seeds:
        e, h = s[None], step
        for _ in range(opt.levels):
            e, sc = best(grid(e, h, opt.fine_points, device))
            h = 2 * h / (opt.fine_points - 1)
        results.append((sc.item(), e[0]))
    sc, e = max(results, key=lambda t: t[0])
    return e.cpu().numpy(), sc


def pattern_score(y, c, eps, kernels, band_bins, device):
    """Cosine similarity between pattern y and the rendered pattern at axis strains eps (3,) or (N, 3)."""
    e = torch.as_tensor(np.atleast_2d(eps), dtype=torch.float64, device=device)
    hkl = torch.tensor(c.hkl, dtype=torch.float64, device=device)
    weight = torch.tensor(c.weight, dtype=torch.float64, device=device)
    return score(y, render(hkl, weight, c.G0, e, kernels, band_bins, device)).cpu().numpy()


def local_reach(opt) -> float:
    """Largest distance per axis the seeded local grids can travel: h (1 + r + r^2 ...), r = 2 / (fine_points - 1)."""
    r = 2.0 / (opt.fine_points - 1)
    return opt.init_half * sum(r**k for k in range(opt.levels))


def refine_adaptive(y, c, kernels, band_bins, device, opt, starts, *, escalate="none", move_frac=0.9,
                    wide_half=8e-3, wide_points=17):
    """Local refinement from start points (K, 3); the first is the proposal. If the result moved at least
    ``move_frac`` of the local reach away from the proposal (the search ran into the edge of its box, so the proposal
    was probably too far off), escalate: "full" = coarse search over +-opt.max_strain around zero strain, "wide" =
    coarse search of +-wide_half around the proposal. The higher-scoring result is returned.
    Returns (strains, score, escalated)."""
    starts = np.atleast_2d(starts)
    e, sc = refine(y, c, kernels, band_bins, device, opt, starts)
    hit = np.abs(e - starts[0]).max() >= move_frac * local_reach(opt)
    if escalate == "none" or not hit:
        return e, sc, False
    if escalate == "full":
        e2, sc2 = refine(y, c, kernels, band_bins, device, opt)
    elif escalate == "wide":
        o2 = SimpleNamespace(**{**vars(opt), "max_strain": wide_half, "coarse_points": wide_points})
        e2, sc2 = refine(y, c, kernels, band_bins, device, o2, center=starts[0])
    else:
        raise ValueError(f"unknown escalate {escalate!r}")
    return (e2, sc2, True) if sc2 > sc else (e, sc, True)


def refine_cem(y, c, kernels, band_bins, device, start, sigma, *, iters=10, pop=384, elite=24, chunk=1024,
               seed=0, sigma_floor=2e-6, nuisance=()):
    """Derivative-free local refinement of up to six cell parameters (cross-entropy method).

    start, sigma: (D,), D = 3 (axis ratios) or 6 (axis and angle ratios), in the ``cell_metric`` parametrisation. A
    parameter with sigma 0 is held fixed at its start value (a known parameter, or a symmetry or problem constraint).
    Each iteration samples ``pop`` cells from N(mean, sigma), scores the rendered patterns, and refits mean and
    sigma to the ``elite`` best; cells with an impossible geometry score -1. Returns (best cell, its score).

    nuisance: names from ("zero_shift", "broaden"), fitted jointly; start and sigma then carry one extra trailing
    entry per name (degrees 2-theta), and the returned vector has the same layout."""
    nn_ = len(nuisance)
    if set(nuisance) - {"zero_shift", "broaden"}:
        raise ValueError(f"unknown nuisance parameters {nuisance}")
    d_cell = len(start) - nn_

    def patterns(ch):
        kw = {n: ch[:, d_cell + i] for i, n in enumerate(nuisance)}
        return render(hkl, weight, c.G0, ch[:, :d_cell], kernels, band_bins, device, **kw)

    hkl = torch.tensor(c.hkl, dtype=torch.float64, device=device)
    weight = torch.tensor(c.weight, dtype=torch.float64, device=device)
    mean = torch.as_tensor(np.asarray(start, np.float64), device=device)
    sig = torch.as_tensor(np.asarray(sigma, np.float64), device=device)
    free = sig > 0
    gen = torch.Generator(device=device).manual_seed(seed)
    best_x, best_s = mean.clone(), -1.0
    for _ in range(iters):
        cand = mean + sig * torch.randn(pop, len(mean), generator=gen, device=device, dtype=torch.float64)
        cand[0] = mean
        sc = torch.cat([score(y, patterns(ch)) for ch in cand.split(chunk)])
        sc = torch.where(cell_metric(c.G0, cand[:, :d_cell], device)[1], sc, torch.full_like(sc, -1.0))
        top = sc.topk(elite)
        if top.values[0].item() > best_s:
            best_s, best_x = top.values[0].item(), cand[top.indices[0]].clone()
        el = cand[top.indices]
        mean = torch.where(free, el.mean(0), mean)  # fixed parameters stay bit-exact
        sig = torch.where(free, el.std(0).clamp_min(sigma_floor), torch.zeros_like(sig))
    return best_x.cpu().numpy(), best_s

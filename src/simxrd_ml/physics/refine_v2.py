"""Batched whole-pattern refinement for Production DB v2 (a Rietveld-like fit with the v2 forward model).

Unknowns per pattern (``PARAMS``): the six cell parameters (ln length ratios, angle changes in rad), the 2-theta zero shift,
ln(crystallite size), thermal displacement and the three instrument lengths. Scale, background and the noise offset enter
linearly. The generator multiplies every reflection by an independent random orientation factor; these thousands of
amplitudes are not fitted but marginalised: they add ``Phi diag(v) Phi^T`` to the noise covariance (``v`` = variance of a
reflection's amplitude, ``Phi`` = its profile), so badly known intensities are down-weighted exactly where reflections overlap.
The generator's grid rounding moves peaks pseudo-randomly by about 0.02 deg; that is treated the same way, as position
jitter. (It is a deterministic function of the exact peak angle, so a likelihood with the exact rounding has a needle at the
true cell. Fitting it would exploit a simulator artefact that no measurement has, and is deliberately not done.)

The fit is Gauss-Newton with Levenberg damping on the marginal likelihood with Gaussian priors taken from the v2 generation
config. It returns the posterior covariance (Laplace approximation), so it doubles as the uncertainty estimate, and any
parameter can be held at a known value (conditional inference). Only the pattern, the reference crystal and the public
generation ranges are used; no label of the fitted sample enters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from simxrd_ml.simulation import v2_torch as vt
from simxrd_ml.simulation.v2_torch import NBINS, START, STEP, PatternParams, V2Simulator

PARAMS = ("ln_a", "ln_b", "ln_c", "d_alpha", "d_beta", "d_gamma", "zero_shift", "ln_size", "thermal", "L", "H", "S")
#                 length ratios (trunc. Gaussian)  angles (rad)               deg     ln nm  A      mm     mm    mm
PRIOR_MEAN = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.1, 0.165, 500.0, 50.0, 25.0)
PRIOR_SD = (0.024, 0.024, 0.024, 0.0025, 0.0025, 0.0025, 0.0632, 0.55, 0.049, 23.1, 1.73, 1.15)
STEPS = (2e-4, 2e-4, 2e-4, 2e-4, 2e-4, 2e-4, 5e-3, 0.02, 5e-3, 5.0, 0.5, 0.5)  # finite-difference steps
BOUNDS_LO = (-0.07, -0.07, -0.07, -0.05, -0.05, -0.05, -0.13, math.log(6.0), 0.03, 440.0, 45.0, 22.0)
BOUNDS_HI = (0.07, 0.07, 0.07, 0.05, 0.05, 0.05, 0.13, math.log(60.0), 0.30, 560.0, 55.0, 28.0)
KERNEL_PARAMS = (7, 9, 10, 11)  # parameters that change the peak profile
REBIN = 4
EDGE = 8  # bins dropped at both ends (zero-shift fill, see data/production_v2.py), multiple of REBIN
ORIENT_REL_SD = 0.087  # rms of the clipped N(1, 0.2) orientation factor over the v2 range of its bound


@dataclass
class FitResult:
    theta: torch.Tensor  # (B, 12)
    cov: torch.Tensor  # (B, 12, 12) posterior covariance (Laplace)
    objective: torch.Tensor  # (B,) negative log marginal posterior (up to a constant); comparable between starts
    chi2: torch.Tensor  # (B,) whitened residual per bin (about 1 for a perfect model)
    iterations: int


def deformed_metric(L0: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Metric tensor of the cells with length ratios exp(theta[:, :3]) and angles alpha0 + theta[:, 3:6] (rad)."""
    p = vt.cell_parameters(L0)
    ln, ang = p[:, :3] * torch.exp(theta[:, :3].double()), p[:, 3:] + theta[:, 3:6].double()
    c = torch.cos(ang)
    G = torch.empty(len(L0), 3, 3, dtype=torch.float64, device=L0.device)
    for i in range(3):
        G[:, i, i] = ln[:, i] ** 2
    for (i, j), k in (((1, 2), 0), ((0, 2), 1), ((0, 1), 2)):
        G[:, i, j] = G[:, j, i] = ln[:, i] * ln[:, j] * c[:, k]
    return G


def theta_to_ratios(L0: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """(B, 6) deformed/initial ratios of a, b, c, alpha, beta, gamma."""
    ang0 = vt.cell_parameters(L0)[:, 3:]
    return torch.cat([torch.exp(theta[:, :3].double()), 1 + theta[:, 3:6].double() / ang0], 1)


def ratios_to_theta(L0: torch.Tensor, ratios: torch.Tensor) -> torch.Tensor:
    ang0 = vt.cell_parameters(L0)[:, 3:]
    return torch.cat([torch.log(ratios[:, :3].double()), (ratios[:, 3:].double() - 1) * ang0], 1)


def rebin(y: torch.Tensor) -> torch.Tensor:
    y = y[..., EDGE:NBINS - EDGE]
    return y.unflatten(-1, (-1, REBIN)).mean(-1)


def noise_sd(y: torch.Tensor) -> torch.Tensor:
    """Per-bin noise sd from third differences of the raw pattern (the signal is smooth on the 0.02 deg scale)."""
    d = torch.diff(y[:, EDGE:NBINS - EDGE], n=3, dim=1)
    return (d.abs().median(1).values / 0.6745 / math.sqrt(20)).clamp_min(1e-3)


class V2Refiner:
    def __init__(self, sim: V2Simulator, max_cov_peaks: int = 1200):
        self.sim, self.dev = sim, sim.device
        self.mean = torch.tensor(PRIOR_MEAN, device=self.dev)
        self.sd = torch.tensor(PRIOR_SD, device=self.dev)
        self.h = torch.tensor(STEPS, device=self.dev)
        self.lo, self.hi = torch.tensor(BOUNDS_LO, device=self.dev), torch.tensor(BOUNDS_HI, device=self.dev)
        self.max_cov_peaks = max_cov_peaks
        u = torch.linspace(-1, 1, NBINS, device=self.dev)
        x = (START + STEP * torch.arange(NBINS, device=self.dev)) / 80.0
        f = x.flip(0)  # pysimxrd flips its polynomial: the basis is powers of the mirrored angle
        self.linear = torch.stack([torch.ones_like(u), f**6, f**5, f**4])  # noise offset + background

    # ------------------------------------------------------------- forward model
    def _kernels(self, th):
        return self.sim.kernels_ft(PatternParams(torch.exp(th[:, 7]), th[:, 8], th[:, 9], th[:, 10], th[:, 11]))

    def _render(self, idx, L0, th, K):
        Ginv = torch.linalg.inv(deformed_metric(L0, th))
        samp, tt, inten_, rows = self.sim.peaks(idx, None, th[:, 8], Ginv=Ginv)
        y = self.sim.render(samp, tt, inten_, len(idx), K, artefacts=False, shift_deg=th[:, 6])
        return y, (samp, tt, inten_)

    def _cov_factor(self, samp, tt, w, K, B, shift, orient_sd):
        """(B, 2 M, n) square-root covariance factors of the strongest reflections, rebinned: amplitude noise (orientation
        factors, profile * w * orient_sd) and position jitter (generator grid rounding, d profile/dx * w * jitter)."""
        sim, nb = self.sim, self.sim.n_bands
        u = (torch.log(torch.tan(torch.deg2rad(tt))) - sim.band_u[0]) / (sim.band_u[1] - sim.band_u[0])
        # rank reflections within each pattern by amplitude, keep the strongest M
        order = torch.argsort(w, descending=True)
        order = order[torch.argsort(samp[order], stable=True)]
        n = torch.bincount(samp, minlength=B)
        start = torch.cat([n.new_zeros(1), n.cumsum(0)[:-1]])
        rank = torch.arange(len(samp), device=self.dev) - start[samp[order]]
        keep = rank < self.max_cov_peaks
        sel, rank = order[keep], rank[keep]
        M = int(rank.max()) + 1 if len(rank) else 1
        pos = (tt[sel] - START) / STEP + vt.mean_shift_bins(tt[sel]) + shift.double()[samp[sel]] / STEP
        b0 = u[sel].floor().clamp(0, nb - 2).long()
        t = (u[sel] - b0).float().clamp(0, 1)[:, None]
        n_out = (NBINS - 2 * EDGE) // REBIN
        edges = EDGE + REBIN * torch.arange(n_out + 1, device=self.dev)
        off = (edges[None] - pos[:, None] - 0.5 + 1600).clamp(1, 3198)  # coarse-bin edges relative to the peak centre
        j = off.floor().long()
        fr = (off - j).float()
        real = torch.fft.irfft(0.5 * (K[0] + K[1]), n=vt.NFFT)
        real = torch.cat([real[..., -1600:], real[..., :1600]], -1)
        cs = torch.cumsum(real, -1)  # index k: sum up to offset k - 1600
        phi = torch.zeros(len(sel), n_out, device=self.dev)
        dphi = torch.zeros_like(phi)
        for db, bw in ((0, 1 - t), (1, t)):
            c = cs[samp[sel], b0 + db]
            q = c.gather(1, j) * (1 - fr) + c.gather(1, j + 1) * fr
            phi += torch.diff(q, dim=1) / REBIN * bw
            c = real[samp[sel], b0 + db]
            dphi += torch.diff(c.gather(1, j) * (1 - fr) + c.gather(1, j + 1) * fr, dim=1) / REBIN * bw
        out = torch.zeros(B, 2 * M, n_out, device=self.dev)
        out[samp[sel], rank] = phi * (w[sel] * orient_sd[samp[sel]])[:, None]
        out[samp[sel], M + rank] = dphi * (w[sel] * vt.shift_jitter_bins(tt[sel]).float())[:, None]
        return out

    # ------------------------------------------------------------- fit
    @torch.no_grad()
    def fit(self, y: torch.Tensor, idx: torch.Tensor, theta0: torch.Tensor, *, iters: int = 12,
            prior_mean: torch.Tensor | None = None, prior_sd: torch.Tensor | None = None, free=None,
            trust: float = 3.0, orient_sd=ORIENT_REL_SD) -> FitResult:
        """Fit patterns y (B, NBINS) of crystals idx from start points theta0 (B, 12).

        prior_mean / prior_sd (B, 12) override the generation-config priors: a small sd holds a parameter at a known value.
        orient_sd: relative sd of the orientation factors, a number or (B,)."""
        B = len(y)
        orient_sd = torch.as_tensor(orient_sd, dtype=torch.float32, device=self.dev).expand(B)
        L0 = self.sim.bank.lattice[idx]
        pm = self.mean.expand(B, -1) if prior_mean is None else prior_mean
        ps = self.sd.expand(B, -1) if prior_sd is None else prior_sd
        P = 1.0 / ps**2
        y = vt.fill_holes(y)
        Y, sig = rebin(y), noise_sd(y) / math.sqrt(REBIN)
        lin = rebin(self.linear)
        n, q = len(PARAMS), 1 + len(lin)
        th = torch.minimum(torch.maximum(theta0.float(), self.lo), self.hi)
        best = {"obj": torch.full((B,), float("inf"), device=self.dev), "th": th.clone(),
                "cov": torch.zeros(B, n, n, device=self.dev), "chi2": torch.zeros(B, device=self.dev)}
        mu = torch.full((B,), 1e-3, device=self.dev)
        for it in range(iters + 1):
            K = self._kernels(th)
            f, (samp, tt, inten_) = self._render(idx, L0, th, K)
            m = f.amax(1, keepdim=True).clamp_min(1e-20)
            amp = 100.0 / m  # working units: model maximum = 100, like the data before noise and background
            J = []
            for j in range(n):
                tp = th.clone()
                tp[:, j] += self.h[j]
                Kj = self._kernels(tp) if j in KERNEL_PARAMS else K
                J.append((rebin(self._render(idx, L0, tp, Kj)[0]) - rebin(f)) * amp / self.h[j])
            F = rebin(f) * amp
            X = torch.cat([F[:, None], lin[None].expand(B, -1, -1)], 1)  # (B, q, nb) linear part: scale, background
            U = self._cov_factor(samp, tt, inten_ * amp[samp, 0], K, B, th[:, 6], orient_sd)
            C = torch.bmm(U.transpose(1, 2), U)
            # model uncertainty floor: 0.1 % of the local signal (profile interpolation, grid rounding)
            C.diagonal(dim1=1, dim2=2).add_(sig[:, None] ** 2 + (1e-3 * F) ** 2)
            Lc = torch.linalg.cholesky(C)
            W = torch.linalg.solve_triangular(Lc, torch.cat([Y[:, None], X, torch.stack(J, 1)], 1).transpose(1, 2),
                                              upper=False)
            yw, Xw, Jw = W[..., 0], W[..., 1:1 + q], W[..., 1 + q:]
            A = torch.bmm(Xw.transpose(1, 2), Xw)
            A = A + 1e-6 * torch.diag_embed(A.diagonal(dim1=1, dim2=2))
            coef = torch.linalg.solve(A, torch.einsum("bni,bn->bi", Xw, yw))
            r = yw - torch.einsum("bni,bi->bn", Xw, coef)
            scale = coef[:, 0]
            d = th - pm
            obj = 0.5 * (r**2).sum(1) + torch.log(Lc.diagonal(dim1=1, dim2=2)).sum(1) + 0.5 * (P * d**2).sum(1)
            obj = torch.nan_to_num(obj, nan=float("inf"))
            good = obj < best["obj"]
            # normal equations with the linear parameters projected out
            Jw = Jw * scale[:, None, None]
            Jp = Jw - torch.bmm(Xw, torch.linalg.solve(A, torch.bmm(Xw.transpose(1, 2), Jw)))
            H = torch.bmm(Jp.transpose(1, 2), Jp) + torch.diag_embed(P)
            g = torch.einsum("bni,bn->bi", Jp, r) - P * d
            if good.any():
                best["obj"] = torch.where(good, obj, best["obj"])
                best["th"] = torch.where(good[:, None], th, best["th"])
                S = 1 / torch.sqrt(H.diagonal(dim1=1, dim2=2))
                cov = torch.linalg.inv(S[:, :, None] * H * S[:, None]) * S[:, :, None] * S[:, None]
                best["cov"] = torch.where(good[:, None, None], cov, best["cov"])
                best["chi2"] = torch.where(good, (r**2).mean(1), best["chi2"])
                self._H, self._g = (torch.where(good[:, None, None], H, getattr(self, "_H", H)) if it else H,
                                    torch.where(good[:, None], g, getattr(self, "_g", g)) if it else g)
            mu = torch.where(good, mu * 0.2, (mu * 10).clamp(max=1e4)).clamp_min(1e-6)
            if it == iters:
                break
            # step from the best point so far (rejected steps retry with more damping)
            Hb, gb = self._H, self._g
            S = 1 / torch.sqrt(Hb.diagonal(dim1=1, dim2=2))
            Hs = S[:, :, None] * Hb * S[:, None] + torch.diag_embed(mu[:, None].expand(-1, n))
            step = torch.linalg.solve(Hs, S * gb) * S
            # trust region in units of the prior sd (keeps one step from jumping over neighbouring reflections)
            big = (step.abs() / (ps.clamp_min(1e-9))).amax(1, keepdim=True)
            step = step * (trust / big).clamp(max=1.0)
            th = torch.minimum(torch.maximum(best["th"] + step, self.lo), self.hi)
        return FitResult(best["th"], best["cov"], best["obj"], best["chi2"], iters)

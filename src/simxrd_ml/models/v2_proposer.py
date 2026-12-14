"""Render-and-compare cell proposer for Production DB v2 ("RC-LSQ").

One token per indexed reference reflection (hkl). Starting from the undeformed cell, every stage

1. predicts where each reflection should be for the current cell estimate and renders the whole pattern there,
2. samples the observed and the rendered pattern in a window around each predicted position, in apparent-strain
   coordinates (Bragg: sin(theta') = sin(theta) / (1 + e)), so a plane-spacing change e appears at e whatever the angle,
3. lets the tokens exchange information (transformer) and emit a residual plane strain and its standard deviation,
4. solves a Bayesian least-squares problem for the six cell parameters and the zero shift: the reflections are the
   data, the v2 generation ranges are the prior. The next stage repeats this with a narrower window.

The least-squares step carries the crystallography (which lattice direction a reflection probes, the tan(theta) signature
that separates a zero shift from strain), returns a posterior covariance, and accepts known parameters as tight priors
(conditional inference) without retraining. Inputs: the perturbed pattern and the reference crystal. No label enters.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from simxrd_ml.models.heads import AttentionPool, mlp
from simxrd_ml.physics.refine_v2 import PRIOR_SD, deformed_metric
from simxrd_ml.physics.reflections import CU_KA
from simxrd_ml.simulation import v2_torch as vt
from simxrd_ml.simulation.v2_torch import NBINS, START, STEP

N_LSQ = 7  # ln a, ln b, ln c, alpha, beta, gamma, zero shift (deg)
ANGLE_SCALE = PRIOR_SD[3]


def lsq_jacobian(hkl: torch.Tensor, G: torch.Tensor, Ginv: torch.Tensor, tan_th: torch.Tensor) -> torch.Tensor:
    """(B, K, 7) derivative of the apparent plane strain d'/d - 1 of each reflection with respect to the unknowns."""
    g = torch.einsum("bij,bkj->bki", Ginv, hkl)
    d2 = 1.0 / (g * hkl).sum(-1).clamp_min(1e-12)
    J = [d2 * g[..., i] * hkl[..., i] for i in range(3)]
    for i, j in ((1, 2), (0, 2), (0, 1)):
        # dG_ij/d(angle) = -|i||j| sin(angle) = -sqrt(G_ii G_jj - G_ij^2)
        s = torch.sqrt((G[:, i, i] * G[:, j, j] - G[:, i, j] ** 2).clamp_min(1e-12))[:, None]
        J.append(-d2 * g[..., i] * g[..., j] * s)
    J.append(-math.radians(1.0) / (2 * tan_th))  # a +1 deg shift looks like a negative strain
    return torch.stack(J, -1)


def sample_windows(y: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of y (B, N) at fractional bins pos (B, K, M); zero outside the grid."""
    b, k, m = pos.shape
    inside = (pos >= 0) & (pos <= NBINS - 1)
    p = pos.clamp(0, NBINS - 1)
    i0 = p.floor().clamp(max=NBINS - 2).long()
    f = (p - i0).to(y.dtype)
    flat = i0.reshape(b, k * m)
    a, c = y.gather(1, flat).view(b, k, m), y.gather(1, flat + 1).view(b, k, m)
    return (a + (c - a) * f) * inside


def preprocess(y: torch.Tensor, edge: int = 5, holes: bool = True) -> torch.Tensor:
    """Edge bins hidden (zero-shift fill), single-bin drop-outs repaired, maximum scaled to 1."""
    y = vt.fill_holes(y) if holes else y.clone()
    y[:, :edge] = 0
    y[:, -edge:] = 0
    return y / y.amax(1, keepdim=True).clamp_min(1e-12)


class Stage(nn.Module):
    def __init__(self, half: float, points: int, layers: int, width: int, heads: int, n_feat: int, first: bool):
        super().__init__()
        self.half, self.points = half, points
        self.register_buffer("e", torch.linspace(-half, half, points), persistent=False)
        self.token = mlp([4 * points + n_feat + (0 if first else width), 2 * width, width])
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.net = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.pool = AttentionPool(width, 2)
        self.nuis = mlp([2 * width, width, 2], final_act=False)

    def forward(self, obs, ren, feat, h, mask):
        def views(w):  # absolute height (square root: weak reflections stay visible) and local shape
            lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
            return torch.sqrt(w.clamp_min(0)), (w - lo) / (hi - lo + 0.005)

        parts = [*views(obs), *views(ren), feat] + ([] if h is None else [h])
        h = self.token(torch.cat(parts, -1))
        h = self.norm(self.net(h, src_key_padding_mask=~mask))
        o = self.out(h)
        eps = self.half * torch.tanh(o[..., 0])
        sd = (self.half * 0.3) * torch.exp(o[..., 1].clamp(-7.0, 3.0))
        return h, eps, sd, self.nuis(self.pool(h, mask))


class CellProposer(nn.Module):
    def __init__(self, max_tokens: int = 160, width: int = 256, heads: int = 8,
                 stages=((0.065, 161, 4), (0.02, 121, 3), (0.008, 97, 3))):
        super().__init__()
        self.K, self.width = max_tokens, width
        self.n_freq = 6
        n_feat = N_LSQ + 3 + 2 * self.n_freq
        self.stages = nn.ModuleList([Stage(h, m, n, width, heads, n_feat, i == 0) for i, (h, m, n) in enumerate(stages)])
        self.register_buffer("sd", torch.tensor(PRIOR_SD[:N_LSQ], dtype=torch.float64), persistent=False)
        self._ktab = None

    # ---------------------------------------------------------------- reference side
    def _kernels(self, sim: vt.V2Simulator, ln_size: torch.Tensor):
        """Peak profiles for the mean instrument, interpolated in ln(size) from a small table."""
        if self._ktab is None or self._ktab[2] is not sim:
            ls = torch.linspace(math.log(6.0), math.log(60.0), 32, device=sim.device)
            o = torch.ones_like(ls)
            K0, K1 = sim.kernels_ft(vt.PatternParams(torch.exp(ls), o, 500 * o, 50 * o, 25 * o))
            self._ktab = (0.5 * (K0 + K1), (float(ls[0]), float(ls[1] - ls[0])), sim)
        tab, (a, d), _ = self._ktab
        u = ((ln_size - a) / d).clamp(0, len(tab) - 1.001)
        i = u.floor().long()
        t = (u - i)[:, None, None]
        K = tab[i] * (1 - t) + tab[i + 1] * t
        return K, K

    def reference(self, sim, idx):
        """Top-K reflections of every reference crystal by undeformed intensity."""
        B = len(idx)
        samp, _, inten_, rows = sim.peaks(idx, sim.bank.lattice[idx], torch.full((B,), 0.165, device=sim.device))
        order = torch.argsort(inten_, descending=True)
        order = order[torch.argsort(samp[order], stable=True)]
        n = torch.bincount(samp, minlength=B)
        start = torch.cat([n.new_zeros(1), n.cumsum(0)[:-1]])
        s = samp[order]
        rank = torch.arange(len(s), device=s.device) - start[s]
        keep = rank < self.K
        s, rank, sel = s[keep], rank[keep], order[keep]
        hkl = torch.zeros(B, self.K, 3, dtype=torch.float64, device=s.device)
        w = torch.zeros(B, self.K, device=s.device)
        hkl[s, rank] = sim.bank.hkl[rows[sel]].double()
        w[s, rank] = inten_[sel]
        mask = torch.arange(self.K, device=s.device)[None] < n[:, None]
        return hkl, w / w.amax(1, keepdim=True).clamp_min(1e-12), mask

    def forward(self, y: torch.Tensor, idx: torch.Tensor, sim: vt.V2Simulator, prior_mean=None, prior_sd=None,
                n_stages: int | None = None) -> list[dict]:
        """y: preprocessed patterns (B, NBINS). prior_mean / prior_sd (B, 7): overrides for known parameters.
        Returns one dict per stage: x (B, 7) estimate, cov (B, 7, 7), ln_size, thermal."""
        B, dev = len(y), y.device
        L0 = sim.bank.lattice[idx]
        with torch.no_grad():
            hkl, inten, mask = self.reference(sim, idx)
            hkl = torch.where(mask[..., None], hkl, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=dev))
        sd0 = self.sd.expand(B, -1) if prior_sd is None else prior_sd.double()
        m0 = torch.zeros(B, N_LSQ, dtype=torch.float64, device=dev) if prior_mean is None else prior_mean.double()
        x = m0.clone()
        ln_size, thermal = torch.full((B,), 3.1, device=dev), torch.full((B,), 0.165, device=dev)
        h, outs = None, []
        for st in self.stages[:n_stages]:
            with torch.no_grad():
                G = deformed_metric(L0, x)
                Gi = torch.linalg.inv(G)
                s = 0.5 * torch.sqrt(torch.einsum("bki,bij,bkj->bk", hkl, Gi, hkl))
                sin_th = (s * CU_KA).clamp(1e-4, 0.95)
                th = torch.asin(sin_th)
                J = lsq_jacobian(hkl, G, Gi, torch.tan(th))
                samp, tt, inten_, _ = sim.peaks(idx, None, thermal, Ginv=Gi)
                ren = sim.render(samp, tt, inten_, B, self._kernels(sim, ln_size), artefacts=False, shift_deg=x[:, 6])
                ren = (ren / ren.amax(1, keepdim=True).clamp_min(1e-12)).clamp_min(0)
                tte = torch.rad2deg(2 * torch.asin((sin_th[..., None] / (1 + st.e.double())).clamp(max=0.999)))
                pos = (tte + x[:, 6, None, None] - START) / STEP + vt.mean_shift_bins(tte)
                obs_w, ren_w = sample_windows(y, pos), sample_windows(ren, pos)
                ang = th.float()[..., None] * 2.0 ** torch.arange(self.n_freq, device=dev)
                feat = torch.cat([(J * self.sd / 0.02).float(), torch.log(inten.clamp_min(1e-5))[..., None] / 5,
                                  torch.tan(th).float()[..., None], (ln_size[:, None, None] - 3).expand(-1, self.K, 1),
                                  torch.sin(ang), torch.cos(ang)], -1)
            h, eps, sd, nu = st(obs_w, ren_w, feat, h, mask)
            with torch.autocast(dev.type, enabled=False):
                c = (mask / (sd.double() ** 2 + 1e-10))
                Js = J * sd0[:, None]
                A = torch.einsum("bk,bki,bkj->bij", c, Js, Js) + torch.eye(N_LSQ, dtype=torch.float64, device=dev)
                rhs = torch.einsum("bk,bki,bk->bi", c, Js, eps.double()) - (x - m0) / sd0
                Lc = torch.linalg.cholesky(A)
                du = torch.cholesky_solve(rhs[..., None], Lc)[..., 0]
                Ai = torch.cholesky_inverse(Lc)
                x_new = x + du * sd0
            ln_size = (3.1 + 0.55 * nu[:, 0].float()).clamp(math.log(6.5), math.log(58.0))
            thermal = (0.165 + 0.05 * nu[:, 1].float()).clamp(0.04, 0.29)
            outs.append({"x": x_new, "cov": Ai * sd0[:, :, None] * sd0[:, None], "ln_size": ln_size, "thermal": thermal,
                         "eps": eps, "eps_sd": sd, "mask": mask, "hkl": hkl, "sin_th": sin_th, "shift": x[:, 6]})
            lim = torch.tensor([0.065] * 3 + [0.04] * 3 + [0.13], dtype=torch.float64, device=dev)
            x = torch.minimum(torch.maximum(x_new.detach(), -lim), lim)
            ln_size, thermal = ln_size.detach(), thermal.detach()
        return outs


# ------------------------------------------------------------------------------------------------ targets and loss
def orbit_targets(L0: torch.Tensor, L1: torch.Tensor, rots: torch.Tensor, n_rots: torch.Tensor) -> tuple:
    """Every symmetry-equivalent description of the deformed cells L1: (B, M, 6) ln length ratios and angle changes
    (rad), plus the validity mask (B, M). rots (B, M, 3, 3): Laue rotations of the reference, identity included."""
    G = L1 @ L1.transpose(1, 2)
    R = rots.double()
    Gm = torch.einsum("bmji,bjk,bmkl->bmil", R, G, R)
    ln = torch.sqrt(torch.diagonal(Gm, dim1=-2, dim2=-1).clamp_min(1e-9))
    cos = torch.stack([Gm[..., 1, 2] / (ln[..., 1] * ln[..., 2]), Gm[..., 0, 2] / (ln[..., 0] * ln[..., 2]),
                       Gm[..., 0, 1] / (ln[..., 0] * ln[..., 1])], -1)
    p0 = vt.cell_parameters(L0)[:, None]
    t = torch.cat([torch.log(ln / p0[..., :3]), torch.acos(cos.clamp(-1, 1)) - p0[..., 3:]], -1)
    return t, torch.arange(R.shape[1], device=R.device)[None] < n_rots[:, None]


def strain_distance(L0: torch.Tensor, Ga: torch.Tensor, Gb: torch.Tensor) -> torch.Tensor:
    """Squared Frobenius norm of the difference of two (Green-Lagrange) strain tensors, for deformed cells given by their
    metric tensors (..., 3, 3) relative to the reference L0 (broadcastable). Independent of basis and of any label."""
    Li = torch.linalg.inv(L0)
    return ((0.5 * Li @ (Ga - Gb) @ Li.transpose(-1, -2)) ** 2).sum((-1, -2))


def nearest_image(x: torch.Tensor, images: torch.Tensor, valid: torch.Tensor, L0: torch.Tensor) -> torch.Tensor:
    """The symmetry-equivalent description (B, 6) whose strain tensor is closest to that of x (B, >= 6)."""
    B, M = images.shape[:2]
    Gx = deformed_metric(L0, x[:, :6])[:, None]
    Gi = deformed_metric(L0.repeat_interleave(M, 0), images.reshape(B * M, 6)).view(B, M, 3, 3)
    d = strain_distance(L0[:, None], Gx, Gi)
    k = torch.where(valid, d, torch.full_like(d, float("inf"))).argmin(1)
    return images[torch.arange(B, device=x.device), k]


def token_targets(o: dict, L0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Apparent strain at which each reflection of the true cell t (B, 7) sits in the window the stage looked at."""
    Gi = torch.linalg.inv(deformed_metric(L0, t))
    s = 0.5 * torch.sqrt(torch.einsum("bki,bij,bkj->bk", o["hkl"], Gi, o["hkl"]))
    tt = 2 * torch.asin((s * CU_KA).clamp(1e-4, 0.97)) + torch.deg2rad(t[:, 6] - o["shift"])[:, None]
    return o["sin_th"] / torch.sin(tt / 2) - 1


def proposer_loss(outs: list[dict], images, valid, zero, ln_size, thermal, sd, L0, halves, nu: float = 4.0,
                  w_token: float = 0.5) -> tuple[torch.Tensor, dict]:
    """Three terms per stage, against the symmetry-equivalent description nearest to the current estimate: per-reflection
    strains (Student-t likelihood with the predicted sd), cell posterior, scaled L1.

    Student-t negative log-likelihood of the posterior (heavy tails: wrong-basin samples must not dominate) plus a
    scaled L1 term, both against the symmetry-equivalent description nearest to the current estimate."""
    total, log = 0.0, {}
    for i, o in enumerate(outs):
        t = nearest_image(o["x"].detach(), images, valid, L0)
        t = torch.cat([t, zero[:, None].double()], 1)
        d = (o["x"] - t) / sd
        C = o["cov"] / sd[:, None] / sd[None] + 1e-9 * torch.eye(N_LSQ, dtype=torch.float64, device=d.device)
        Lc = torch.linalg.cholesky(C)
        m2 = (torch.linalg.solve_triangular(Lc, d[..., None], upper=False)[..., 0] ** 2).sum(-1)
        nll = 0.5 * (nu + N_LSQ) * torch.log1p(m2 / nu) + torch.log(torch.diagonal(Lc, dim1=1, dim2=2)).sum(-1)
        l1 = d.abs().mean(-1)
        e = token_targets(o, L0, t).float()
        m = (o["mask"] & (e.abs() < halves[i])).float()  # reflections that left the window carry no target
        tsd = o["eps_sd"].float()
        zt = ((o["eps"].float() - e) / tsd) ** 2
        tok = (0.5 * (nu + 1) * torch.log1p(zt / nu) + torch.log(tsd / halves[i])) * m
        tok = tok.sum(1) / m.sum(1).clamp_min(1)
        aux = F.smooth_l1_loss(o["ln_size"], ln_size, beta=0.1) + 4 * F.smooth_l1_loss(o["thermal"], thermal, beta=0.02)
        w = (i + 1) / len(outs)
        total = total + w * (0.1 * nll.mean() + l1.mean() + 0.3 * aux + w_token * tok.mean())
        log[f"len{i}"] = float((o["x"].detach()[:, :3] - t[:, :3]).abs().mean())
        log[f"nll{i}"] = float(nll.detach().mean())
        log[f"tok{i}"] = float(tok.detach().mean())
    return total, log

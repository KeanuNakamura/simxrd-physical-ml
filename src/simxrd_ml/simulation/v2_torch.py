"""Batched torch re-implementation of the Production DB v2 forward model (pysimxrd "pymatgen" path, v2 settings).

``CrystalBank`` holds many reference crystals on the device; ``V2Simulator`` renders batches of patterns for arbitrary
cells and instrument / sample parameters, and ``V2Sampler`` draws parameters from the v2 generation config. Patterns
made here are **simulated**: they follow the production generator closely (checked against the real v2 subset by
``scripts/v2_validate_simulator.py``) but they are not Production data and are always labelled so.

Fidelity notes (what pysimxrd does, and how it is represented)
* Each peak is Voigt(Scherrer) * axial-divergence ramp * 0.1 deg slit * Gaussian(var 0.001), convolved with
  ``mode='same'`` on a local grid that starts at round(mu - gap, 2). The grid rounding and the parity of the local array
  move peaks by a deterministic amount of up to ~0.08 deg that depends on mu only: reproduced in ``peak_bins``.
* The peak shape changes slowly with mu. It is evaluated exactly on ``n_bands`` centres (uniform in ln tan mu) and
  interpolated linearly between them, which replaces thousands of convolutions by a few dozen FFTs per pattern.
* pysimxrd maps the local grid to the pattern grid by nearest index. For peaks at 2theta = 29.9-30.0 and 39.7-40.4 deg
  half of the grid offsets are exact ties that floating-point noise resolves inconsistently, so single bins of the peak are
  never written: the production patterns contain comb-like holes there. ``_comb_peaks`` reproduces them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from simxrd_ml.physics.reflections import CU_KA
from simxrd_ml.simulation.v2_crystal import CrystalFactors

START, STEP, NBINS = 10.0, 0.02, 3500
NFFT = 8192
TT_MIN, TT_MAX = 10.0, 80.0
SCHERRER_K = 0.888
V2_RANGES = {  # config/generation_config.json of the representative subset
    "grain_size_strata_nm": ((8.0, 16.0), (16.0, 30.0), (30.0, 50.0)),
    "thermal_displacement_A": (0.08, 0.25), "orientation_randomness_bound": (0.04, 0.16),
    "background_ratio": (0.01, 0.05), "noise_ratio": (0.003, 0.02), "detector_sample_distance": (460.0, 540.0),
    "slit_half_height": (47.0, 53.0), "sample_half_height": (23.0, 27.0), "lattice_shear_bound": (0.001, 0.003),
    "stretch_sigma": 0.03, "stretch_bound": 0.05, "zero_shift_bins": 5}


class CrystalBank:
    """Concatenated reflection tables of many crystals on one device (CSR layout over reflections)."""

    def __init__(self, crystals: list[CrystalFactors], device, max_elements: int = 8):
        self.device = torch.device(device)
        n = np.array([len(c.hkl) for c in crystals], np.int64)
        self.count = torch.tensor(n, device=device)
        self.offset = torch.tensor(np.concatenate([[0], np.cumsum(n)[:-1]]), device=device)
        E = min(max_elements, max(c.G.shape[1] for c in crystals))
        if max(c.G.shape[1] for c in crystals) > E:
            raise ValueError("a crystal has more elements than max_elements")
        hkl = np.concatenate([c.hkl for c in crystals]).astype(np.int16)
        G = np.zeros((len(hkl), E), np.complex64)
        Z, ab = np.zeros((len(crystals), E), np.float32), np.zeros((len(crystals), E, 4, 2), np.float32)
        o = 0
        for i, c in enumerate(crystals):
            e = c.G.shape[1]
            G[o:o + len(c.hkl), :e] = c.G
            Z[i, :e], ab[i, :e] = c.Z, c.ab
            o += len(c.hkl)
        self.hkl = torch.from_numpy(hkl).to(device)
        self.G = torch.view_as_real(torch.from_numpy(G)).to(device)  # (R, E, 2)
        self.Z, self.ab = torch.from_numpy(Z).to(device), torch.from_numpy(ab).to(device)
        self.lattice = torch.tensor(np.stack([c.lattice for c in crystals]), dtype=torch.float64, device=device)

    def __len__(self) -> int:
        return len(self.count)

    def gather(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Flat reflection rows of crystals idx (B,) -> (rows (P,), sample index (P,))."""
        n = self.count[idx]
        samp = torch.repeat_interleave(torch.arange(len(idx), device=self.device), n)
        start = torch.repeat_interleave(self.offset[idx] - torch.cat([n.new_zeros(1), n.cumsum(0)[:-1]]), n)
        return start + torch.arange(len(samp), device=self.device), samp


def voigt(x: torch.Tensor, gamma: torch.Tensor, sigma2: torch.Tensor) -> torch.Tensor:
    """Voigt density via Weideman's rational approximation of the Faddeeva function (N = 32, ~1e-7 relative)."""
    N = 32
    L = math.sqrt(N / math.sqrt(2))
    M2 = 4 * N
    k = np.arange(-2 * N + 1, 2 * N)
    t = L * np.tan(k * np.pi / M2)
    f = np.concatenate([[0], np.exp(-t**2) * (L**2 + t**2)])
    a = np.real(np.fft.fft(np.fft.fftshift(f))) / M2
    a = np.flipud(a[1:N + 1])
    s = torch.sqrt(2 * sigma2)
    xr = x / s
    z = torch.complex(xr, (gamma / s).expand_as(xr))
    iz = torch.complex(-z.imag, z.real)
    Zr = (L + iz) / (L - iz)
    p = torch.zeros_like(z)
    for c in a:
        p = p * Zr + float(c)
    w = 2 * p / (L - iz) ** 2 + (1 / math.sqrt(math.pi)) / (L - iz)
    return w.real / (s * math.sqrt(math.pi))


def gap_of(mu: torch.Tensor) -> torch.Tensor:
    g = torch.full_like(mu, 30.0)
    for hi, v in ((30, 20.0), (20, 15.0), (15, 10.0), (10, 7.8)):
        g = torch.where(mu <= hi, torch.full_like(mu, v), g)
    return g


def peak_bins(mu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Where pysimxrd puts a peak at mu (float64 degrees): (integer bin of the local-grid centre, residual phase in
    bins that the Voigt and Gaussian factors carry on top). Reproduces np.round / np.arange / argmin semantics."""
    g = gap_of(mu)
    # tensor divisors: CUDA turns division by a Python scalar into a multiplication by its reciprocal, which is not
    # the IEEE division numpy does, and the array parity below hangs on the last bit
    hundred, step = torch.full_like(mu, 100.0), torch.full_like(mu, STEP)
    x0 = torch.round((mu - g) * 100) / hundred
    x1 = torch.round((mu + g) * 100) / hundred
    n = torch.ceil((x1 - x0) / step)
    half = torch.round(g / STEP)
    centre = 4 * half - 3 * torch.floor((n - 1) / 2) - 0.0  # index on the local grid of the 4-fold 'same' convolution
    delta = mu - x0 - half * STEP  # |delta| <= 0.005 deg: sub-grid phase of mu
    xc = x0 + centre * ((x0 + STEP) - x0)
    i = torch.floor((xc - START) / STEP + 1e-6)
    lo, hi = START + i * ((START + STEP) - START), START + (i + 1) * ((START + STEP) - START)
    i = torch.where((lo - xc).abs() <= (hi - xc).abs(), i, i + 1)
    return i.long(), (2 * delta / STEP)


def mean_shift_bins(mu: torch.Tensor) -> torch.Tensor:
    """Average placement offset of pysimxrd peaks in bins (linear fit to 2e6 random positions; about +0.055 deg)."""
    return 3.2 - 0.009 * mu


def shift_jitter_bins(mu: torch.Tensor) -> torch.Tensor:
    """Standard deviation of the placement offset around ``mean_shift_bins``. Above 30 deg (and at 15-20 deg) 12-24 % of
    the peaks miss the +0.06 deg array-parity offset, which looks like a random position error of about 0.02 deg."""
    quiet = (mu <= 15) | ((mu > 20) & (mu <= 30))
    return torch.where(quiet, torch.full_like(mu, 0.38), torch.full_like(mu, 1.12))


COMB_RANGES = ((29.80, 30.0), (39.60, 40.50))  # local grids that start at 10.0 deg: ties in the grid mapping


def comb_candidates(mu: torch.Tensor) -> torch.Tensor:
    """Peaks whose local grid sits half a bin off the pattern grid inside the angle ranges with floating-point ties."""
    x0 = torch.round((mu - gap_of(mu)) * 100)
    m = torch.zeros_like(mu, dtype=torch.bool)
    for lo, hi in COMB_RANGES:
        m |= (mu >= lo) & (mu <= hi)
    return m & (torch.remainder(x0, 2) == 1)


@dataclass
class PatternParams:
    """One row per pattern. Angles in degrees, lengths in mm (instrument), nm (size), Angstrom (thermal)."""

    size_nm: torch.Tensor
    thermal_A: torch.Tensor
    L: torch.Tensor
    H: torch.Tensor
    S: torch.Tensor


class V2Simulator:
    def __init__(self, bank: CrystalBank, n_bands: int = 40):
        self.bank, self.device = bank, bank.device
        u = torch.linspace(math.log(math.tan(math.radians(9.99))), math.log(math.tan(math.radians(80.01))), n_bands,
                           dtype=torch.float64, device=self.device)
        self.band_u = u
        self.band_mu = torch.rad2deg(torch.atan(torch.exp(u)))
        self.n_bands = n_bands
        self.half = 1500
        off = torch.arange(-self.half, self.half + 1, device=self.device, dtype=torch.float32) * STEP
        self.off = off
        g = gap_of(self.band_mu).float()
        self.window = (off[None].abs() <= g[:, None] - 0.5 * STEP)  # local-grid truncation of each band
        self._build_tables()

    # ------------------------------------------------------------------ kernels
    def _build_tables(self, n_size: int = 64, size_range=(5.0, 65.0)) -> None:
        """Spectra of Voigt * slit * Gaussian per (size, band): they depend on the crystallite size only, so they are
        tabulated once (float64) and interpolated linearly in ln(size)."""
        ls = torch.linspace(math.log(size_range[0]), math.log(size_range[1]), n_size, dtype=torch.float64, device=self.device)
        x = torch.arange(-self.half, self.half + 1, device=self.device, dtype=torch.float64) * STEP
        mu = self.band_mu[:, None]
        sg = torch.fft.rfft(self._wrap((x.abs() <= 0.0501).double()), n=NFFT) \
            * torch.fft.rfft(self._wrap(torch.exp(-0.5 * x**2 / 0.001)), n=NFFT)
        tab = []
        for v in ls:
            G = torch.rad2deg(SCHERRER_K * CU_KA / (torch.exp(v) * 10 * torch.cos(torch.deg2rad(mu / 2))))
            V = voigt(x[None], G / 2, G**2 / (8 * math.sqrt(2))) * self.window
            f = torch.fft.rfft(self._wrap(V), n=NFFT) * sg
            tab.append((f / f[:, :1].real).to(torch.complex64))
        self._vt = torch.stack(tab)  # (n_size, n_bands, F)
        self._ls0, self._dls = float(ls[0]), float(ls[1] - ls[0])
        m = min(600, self.half)  # the axial ramp reaches at most 8.5 deg to the left (lowest angle)
        xl = torch.arange(-m, 1, device=self.device, dtype=torch.float32) * STEP
        mu = self.band_mu.float()[:, None]
        q = torch.sin(torch.deg2rad(-xl)) * torch.sin(torch.deg2rad(2 * mu + xl)) / torch.cos(torch.deg2rad(mu)) ** 2
        # (cos(mu+x)/cos mu)^2 - 1 = sin(-x) sin(2 mu + x) / cos^2 mu, without cancellation near x = 0
        self._ax_h = torch.sqrt(q.clamp_min(1e-12))  # h / L
        self._ax_cos = torch.cos(torch.deg2rad(mu + xl))
        self._ax_left = (xl < -0.5 * STEP) & (xl.abs() <= gap_of(self.band_mu).float()[:, None] - 0.5 * STEP)
        self._ax_m = m

    def kernels_ft(self, p: PatternParams) -> tuple[torch.Tensor, torch.Tensor]:
        """rfft (NFFT) of the peak profiles at the band centres, (B, n_bands, F) for mu on/below its grid point and the
        variant for mu above it (pysimxrd's ``x < mu`` cut-off then includes one more bin). Sum of each profile * STEP = 1."""
        u = ((torch.log(p.size_nm.float()) - self._ls0) / self._dls).clamp(0, len(self._vt) - 1.001)
        i = u.floor().long()
        t = (u - i)[:, None, None]
        V = self._vt[i] * (1 - t) + self._vt[i + 1] * t
        Hl, Sl = (p.H / p.L)[:, None, None].float(), (p.S / p.L)[:, None, None].float()
        h = self._ax_h[None]
        W = torch.where((Hl - Sl <= h) & (h <= Hl + Sl), Hl + Sl - h, torch.zeros_like(h))
        ax = torch.where(self._ax_left, W / (h * self._ax_cos), torch.zeros_like(h))
        ax = ax / ax.amax(-1, keepdim=True).clamp_min(1e-20)
        A0 = torch.cumsum(ax, -1) * self._ax_left  # ramp up to the last grid point below mu
        top = ax.sum(-1)  # height of the plateau: the extra bin when mu lies above its grid point
        buf = A0.new_zeros(*A0.shape[:2], NFFT)
        buf[..., 0] = A0[..., -1]
        buf[..., -self._ax_m:] = A0[..., :-1]
        Af = torch.fft.rfft(buf, n=NFFT)
        K0, K1 = V * Af, V * (Af + top[..., None])
        return K0 / (Af[..., :1].real * STEP), K1 / ((Af[..., :1].real + top[..., None]) * STEP)

    def _wrap(self, t: torch.Tensor) -> torch.Tensor:
        """Place a kernel sampled at offsets -half..half into an NFFT buffer with offset 0 at index 0."""
        out = t.new_zeros(*t.shape[:-1], NFFT)
        out[..., : self.half + 1] = t[..., self.half:]
        out[..., -self.half:] = t[..., : self.half]
        return out

    # ------------------------------------------------------------------ peaks
    def peaks(self, idx: torch.Tensor, lattice: torch.Tensor, thermal_A: torch.Tensor | None = None,
              Ginv: torch.Tensor | None = None):
        """Reflections of crystals idx (B,) in cells ``lattice`` (B, 3, 3): (sample (P,), 2theta (P,) float64,
        intensity (P,) incl. thermal factor, row (P,) into the bank). Reflections outside 10-80 deg are dropped."""
        rows, samp = self.bank.gather(idx)
        hkl = self.bank.hkl[rows].to(torch.float64)
        if Ginv is None:
            Ginv = torch.linalg.inv(lattice @ lattice.transpose(1, 2))
        s = 0.5 * torch.sqrt(torch.einsum("pi,pij,pj->p", hkl, Ginv[samp], hkl))
        sl = s * CU_KA
        ok = (sl >= math.sin(math.radians(TT_MIN / 2))) & (sl <= math.sin(math.radians(TT_MAX / 2)))
        rows, samp, s, sl = rows[ok], samp[ok], s[ok], sl[ok]
        th = torch.asin(sl)
        inten_ = self.intensity(rows, idx[samp], s.float(), th.float())
        if thermal_A is not None:
            inten_ = inten_ * torch.exp(-16.0 / 3 * math.pi**2 * thermal_A[samp] ** 2 * (s.float() ** 2))
        return samp, torch.rad2deg(2 * th), inten_, rows

    def intensity(self, rows, cryst, s, th):
        s2 = s[:, None] ** 2
        ab = self.bank.ab[cryst]
        f = self.bank.Z[cryst] - 41.78214 * s2 * (ab[..., 0] * torch.exp(-ab[..., 1] * s2[..., None])).sum(-1)
        F = (f[..., None] * self.bank.G[rows]).sum(1)
        return 2 * (F**2).sum(-1) * (1 + torch.cos(2 * th) ** 2) / (torch.sin(th) ** 2 * torch.cos(th))

    # ------------------------------------------------------------------ rendering
    def render(self, samp, tt, w, B: int, K: tuple[torch.Tensor, torch.Tensor], artefacts: bool = True,
               shift_deg: torch.Tensor | None = None, holes: bool = True) -> torch.Tensor:
        """Sum of peak profiles on the 3500-bin grid, (B, NBINS). tt float64 degrees, w peak weights.

        artefacts=True places peaks with pysimxrd's grid rounding; False uses the mean position shift (smooth in tt, for
        optimisation). shift_deg (B,): continuous zero shift applied after the rounding, as the generator does (it
        shifts the finished pattern). holes=False renders the affected peaks without the grid-mapping holes."""
        nb = self.n_bands
        u = (torch.log(torch.tan(torch.deg2rad(tt))) - self.band_u[0]) / (self.band_u[1] - self.band_u[0])
        b0 = u.floor().clamp(0, nb - 2).long()
        t = (u - b0).float().clamp(0, 1)
        extra = None
        if artefacts:
            i0, ph = peak_bins(tt)
            above = (ph > 0).long()
            if shift_deg is not None:
                pos = i0 + ph + shift_deg.double()[samp] / STEP
                i0 = torch.round(pos).long()
                ph = pos - i0
            comb = comb_candidates(tt) if holes else torch.zeros_like(above, dtype=torch.bool)
            if comb.any():
                extra = self._comb_peaks(samp[comb], tt[comb], w[comb], b0[comb], t[comb], above[comb], B, K)
                w = torch.where(comb, torch.zeros_like(w), w)
        else:  # mean artefact, half of the cut-off bins
            pos = (tt - START) / STEP + mean_shift_bins(tt) + (0 if shift_deg is None else shift_deg.double()[samp] / STEP)
            i0 = torch.round(pos).long()
            ph, above = pos - i0, None
        ph = ph.float()
        # 4-point Lagrange split of the sub-bin phase (|ph| <= 0.5): keeps the profile shape to third order
        c = torch.stack([-ph * (ph - 1) * (ph - 2) / 6, (ph + 1) * (ph - 1) * (ph - 2) / 2,
                         -(ph + 1) * ph * (ph - 2) / 2, (ph + 1) * ph * (ph - 1) / 6], 1)
        PAD = 64
        N = NBINS + 2 * PAD
        pos4 = (i0[:, None] + torch.arange(-1, 3, device=tt.device) + PAD)
        good = (pos4 >= 0) & (pos4 < N)
        pos4 = pos4.clamp(0, N - 1)
        out = 0
        variants = ((0, K[0]), (1, K[1]))
        for v, Kf in variants:
            vw = w if above is None else w * (above == v)
            if above is None:
                vw = vw * 0.5
            buf = torch.zeros(B * nb * N, device=tt.device)
            for db, bw in ((0, 1 - t), (1, t)):
                base = (samp * nb + b0 + db)[:, None] * N
                buf = buf.index_add(0, (base + pos4).reshape(-1), ((vw * bw)[:, None] * c * good).reshape(-1))
            out = out + (torch.fft.rfft(buf.view(B, nb, N), n=NFFT) * Kf).sum(1)
        y = torch.fft.irfft(out, n=NFFT)[:, PAD:PAD + NBINS]
        return y if extra is None else y + extra

    def _comb_peaks(self, samp, mu, w, b0, t, above, B: int, K) -> torch.Tensor:
        """Peaks with grid-mapping ties, added bin by bin with pysimxrd's exact index arithmetic (last write wins)."""
        g = gap_of(mu)
        hundred, step = torch.full_like(mu, 100.0), torch.full_like(mu, STEP)
        x0 = torch.round((mu - g) * 100) / hundred
        n = torch.ceil((torch.round((mu + g) * 100) / hundred - x0) / step)
        half = torch.round(g / step)
        centre = 4 * half - 3 * torch.floor((n - 1) / 2)
        ph = (2 * (mu - x0 - half * STEP) / step).float()
        prof = torch.zeros(len(mu), NFFT, device=mu.device)
        for v in (0, 1):
            for db, bw in ((0, 1 - t), (1, t)):
                m = above == v
                if m.any():
                    prof[m] += torch.fft.irfft(K[v][samp[m], b0[m] + db], n=NFFT) * bw[m, None]
        j = torch.arange(int(n.max()), device=mu.device, dtype=torch.float64)[None]
        x = x0[:, None] + j * ((x0 + STEP) - x0)[:, None]
        G = START + torch.arange(NBINS, device=mu.device, dtype=torch.float64) * ((START + STEP) - START)
        i = torch.searchsorted(G, x).clamp(1, NBINS - 1)
        i = torch.where((G[i - 1] - x).abs() <= (G[i] - x).abs(), i - 1, i)
        ok = (j < n[:, None]) & (x >= G[0]) & (x <= G[-1])
        nxt = torch.cat([i[:, 1:], torch.full_like(i[:, :1], -1)], 1)
        nxt_ok = torch.cat([ok[:, 1:], torch.zeros_like(ok[:, :1])], 1)
        ok = ok & ~((nxt == i) & nxt_ok)
        off = (j - centre[:, None]).long()
        p = ph[:, None]
        c = (-p * (p - 1) * (p - 2) / 6, (p + 1) * (p - 1) * (p - 2) / 2, -(p + 1) * p * (p - 2) / 2,
             (p + 1) * p * (p - 1) / 6)
        val = sum(ck * prof.gather(1, torch.remainder(off - k, NFFT)) for k, ck in zip((-1, 0, 1, 2), c))
        flat = (samp[:, None] * NBINS + i)[ok]
        return torch.zeros(B * NBINS, device=mu.device).index_add(0, flat, (val * w[:, None])[ok]).view(B, NBINS)


def fill_holes(y: torch.Tensor, n_sigma: float = 8.0) -> torch.Tensor:
    """Repair single-bin drop-outs (pysimxrd's grid-mapping holes near 2theta = 30 and 40 deg).

    A diffraction pattern is smooth on the 0.02 deg scale, so a bin that lies far below both neighbours (n_sigma noise
    sd, estimated from the pattern itself) is not physical; it is replaced by the neighbours' mean."""
    d = torch.diff(y[:, 8:-8], n=3, dim=1).abs().median(1, keepdim=True).values / 0.6745 / math.sqrt(20)
    lo = torch.minimum(y[:, :-2], y[:, 2:])
    bad = (lo - y[:, 1:-1]) > n_sigma * d.clamp_min(1e-4)
    bad[:, :8] = bad[:, -8:] = False
    out = y.clone()
    out[:, 1:-1] = torch.where(bad, 0.5 * (y[:, :-2] + y[:, 2:]), y[:, 1:-1])
    return out


# ---------------------------------------------------------------------- parameter sampling (v2 config)
def lattice_from_draws(L0: torch.Tensor, stretch: torch.Tensor, shear: torch.Tensor) -> torch.Tensor:
    """S @ diag(stretch) @ L0 with unit-diagonal S; shear order ab, ac, ba, bc, ca, cb (README of the subset)."""
    S = torch.eye(3, dtype=L0.dtype, device=L0.device).repeat(len(L0), 1, 1)
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))):
        S[:, i, j] = shear[:, k]
    return S @ (stretch[:, :, None] * L0)


def cell_parameters(L: torch.Tensor) -> torch.Tensor:
    """(B, 6): lengths (A) and angles alpha, beta, gamma (radians) of row-vector lattices."""
    ln = L.norm(dim=2)
    u = L / ln[:, :, None]
    ang = [torch.acos((u[:, i] * u[:, j]).sum(1).clamp(-1, 1)) for i, j in ((1, 2), (0, 2), (0, 1))]
    return torch.cat([ln, torch.stack(ang, 1)], 1)


def background_noise(y: torch.Tensor, coef: torch.Tensor, ratio: torch.Tensor, noise_ratio: torch.Tensor,
                     gen=None) -> torch.Tensor:
    """pysimxrd background (flipped random degree-6 polynomial) and uniform noise, relative to the pattern maximum."""
    x = torch.arange(NBINS, device=y.device, dtype=torch.float64) * STEP + START
    p = torch.zeros(len(y), NBINS, device=y.device, dtype=torch.float64)
    for k in range(coef.shape[1]):
        p = p * x + coef[:, k:k + 1]
    p = p - p.amin(1, keepdim=True)
    p = (p / p.amax(1, keepdim=True)).flip(1).float()
    m = y.amax(1, keepdim=True)
    return y + p * m * ratio[:, None] + torch.rand(y.shape, device=y.device, generator=gen) * m * noise_ratio[:, None]


class V2Sampler:
    """Random perturbed patterns for crystals of a bank, drawn from the v2 generation config."""

    def __init__(self, sim: V2Simulator, seed: int = 0):
        self.sim = sim
        self.gen = torch.Generator(device=sim.device).manual_seed(seed)

    def _u(self, n, lo, hi, shape=()):
        return lo + (hi - lo) * torch.rand((n, *shape), device=self.sim.device, generator=self.gen)

    def draw(self, idx: torch.Tensor) -> dict:
        n, R, dev = len(idx), V2_RANGES, self.sim.device
        from torch.special import ndtr, ndtri

        hi = ndtr(torch.tensor(R["stretch_bound"] / R["stretch_sigma"], dtype=torch.float64, device=dev))
        v = torch.rand((n, 3), device=dev, generator=self.gen, dtype=torch.float64)
        stretch = 1 + R["stretch_sigma"] * ndtri((1 - hi) + v * (2 * hi - 1))
        bound = self._u(n, *R["lattice_shear_bound"])
        shear = (bound[:, None] * self._u(n, -1, 1, (6,))).double()
        strata = torch.tensor(R["grain_size_strata_nm"], device=dev)[torch.randint(0, 3, (n,), device=dev, generator=self.gen)]
        size = strata[:, 0] + (strata[:, 1] - strata[:, 0]) * self._u(n, 0, 1)
        L0 = self.sim.bank.lattice[idx]
        L1 = lattice_from_draws(L0, stretch, shear)
        p0, p1 = cell_parameters(L0), cell_parameters(L1)
        return {"idx": idx, "lattice": L1, "ratio": p1 / p0, "size_nm": size,
                "thermal_A": self._u(n, *R["thermal_displacement_A"]),
                "orient_b": self._u(n, *R["orientation_randomness_bound"]),
                "bg_ratio": self._u(n, *R["background_ratio"]), "noise_ratio": self._u(n, *R["noise_ratio"]),
                "L": self._u(n, *R["detector_sample_distance"]), "H": self._u(n, *R["slit_half_height"]),
                "S": self._u(n, *R["sample_half_height"]),
                "bg_coef": torch.randn((n, 7), device=dev, generator=self.gen, dtype=torch.float64),
                "shift_bins": torch.randint(-R["zero_shift_bins"], R["zero_shift_bins"] + 1, (n,), device=dev,
                                            generator=self.gen)}

    @torch.no_grad()
    def patterns(self, d: dict, orient: torch.Tensor | None = None, noise: bool = True, holes: bool = True) -> torch.Tensor:
        """Perturbed patterns (B, NBINS), max 100 before the zero shift, zero fill at the shifted edge."""
        sim, B = self.sim, len(d["idx"])
        samp, tt, inten_, _ = sim.peaks(d["idx"], d["lattice"], d["thermal_A"])
        if orient is None:
            o = 1 + 0.2 * torch.randn(len(inten_), device=inten_.device, generator=self.gen)
            b = d["orient_b"][samp]
            orient = torch.minimum(torch.maximum(o, 1 - b), 1 + b)
        K = sim.kernels_ft(PatternParams(d["size_nm"], d["thermal_A"], d["L"], d["H"], d["S"]))
        y = sim.render(samp, tt, inten_ * orient, B, K, holes=holes).clamp_min(0)
        if noise:
            y = background_noise(y, d["bg_coef"], d["bg_ratio"], d["noise_ratio"], self.gen)
        y = y * (100.0 / y.amax(1, keepdim=True).clamp_min(1e-20))
        pos = torch.arange(NBINS, device=y.device)[None] - d["shift_bins"][:, None]
        return torch.where((pos >= 0) & (pos < NBINS), y.gather(1, pos.clamp(0, NBINS - 1)), torch.zeros_like(y))


def ideal_sticks(sim: V2Simulator, idx: torch.Tensor) -> torch.Tensor:
    """Ideal channel: undeformed pymatgen sticks added into the nearest bin, maximum 100 (checked on the v2 subset)."""
    samp, tt, inten_, _ = sim.peaks(idx, sim.bank.lattice[idx])
    b = torch.round((tt - START) / STEP).long()
    ok = (b >= 0) & (b < NBINS)
    y = torch.zeros(len(idx) * NBINS, device=tt.device).index_add(0, (samp * NBINS + b)[ok], inten_[ok]).view(-1, NBINS)
    return y * (100.0 / y.amax(1, keepdim=True).clamp_min(1e-20))

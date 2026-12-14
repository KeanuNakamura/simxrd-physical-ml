"""Peak lists and pattern rendering for the synthetic development data.

* ``lattice_only_peaks``: Bragg positions of every reflection of a lattice (no structure factors, so no
  pymatgen). Peak **positions are exact**; intensities are a deterministic pseudo-random function of (h, k, l)
  times the Lorentz-polarization factor and a Debye–Waller-like decay. They are **not physical**, but they
  are identical for a reference and a strained lattice, which is all a positional test needs.
* ``pymatgen_peaks``: pymatgen's ``XRDCalculator`` (kinematic structure factors, LP factor) at 1.54184 Å,
  the simulator used for the upstream pretraining data.
* ``render_pattern``: Gaussian or pseudo-Voigt profiles with Caglioti broadening (U, V, W in deg²) and
  optional Scherrer size broadening (unit-area profiles: peak lists carry integrated intensities),
  max-normalized, with optional background and noise.

Development fixture only: Production DB patterns come from the collaborator's simulator, whose profile and
normalization may differ (docs/LIMITATIONS.md).
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np

from simxrd_ml.preprocessing.grid import CU_KA_PYMATGEN, lorentz_polarization

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


@dataclass
class ProfileConfig:
    kind: str = "gaussian"  # gaussian | pseudo_voigt
    U: float = 0.05  # Caglioti (deg²), upstream pretraining simulator values
    V: float = -0.06
    W: float = 0.07
    eta: float = 0.5  # Lorentzian fraction for pseudo_voigt
    crystallite_size_nm: float | None = None  # Scherrer size broadening (None = off)
    scherrer_k: float = 0.9
    wavelength: float = CU_KA_PYMATGEN
    normalize_max: float | None = 100.0
    background: float = 0.0  # constant background as a fraction of the max (before normalization)
    noise_std: float = 0.0  # Gaussian noise std as a fraction of normalize_max
    cutoff_fwhm: float = 12.0  # profile evaluated within ± cutoff_fwhm × FWHM

    def __post_init__(self) -> None:
        if self.kind not in ("gaussian", "pseudo_voigt"):
            raise ValueError(f"Unknown profile kind {self.kind!r}")

    def to_dict(self) -> dict:
        return asdict(self)


def peak_fwhm(two_theta_deg: np.ndarray, prof: ProfileConfig) -> np.ndarray:
    """Instrumental (Caglioti) FWHM combined in quadrature with Scherrer size broadening, degrees 2θ."""
    th = np.deg2rad(np.asarray(two_theta_deg, dtype=np.float64)) / 2.0
    t = np.tan(th)
    h2 = np.clip(prof.U * t**2 + prof.V * t + prof.W, 1e-8, None)
    if prof.crystallite_size_nm:
        beta = prof.scherrer_k * prof.wavelength / (prof.crystallite_size_nm * 10.0 * np.cos(th))  # rad
        h2 = h2 + np.rad2deg(beta) ** 2
    return np.sqrt(h2)


def _hkl_weight(hkl: np.ndarray) -> np.ndarray:
    """Deterministic pseudo-random weight in [0.1, 1.1) per reflection, symmetric under hkl → -hkl."""
    h = np.abs(hkl).astype(np.float64)
    s = np.sin(h[:, 0] * 12.9898 + h[:, 1] * 78.233 + h[:, 2] * 37.719 + 0.5) * 43758.5453
    return 0.1 + (s - np.floor(s))


def lattice_only_peaks(L: np.ndarray, wavelength: float = CU_KA_PYMATGEN, two_theta_range=(2.0, 100.0),
                       b_factor: float = 1.0, merge_tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """(two_theta_deg, intensity) of all reflections of lattice L (rows = a, b, c in Å) inside the range."""
    L = np.asarray(L, dtype=np.float64)
    recip = np.linalg.inv(L).T  # rows a*, b*, c* (no 2π)
    lo, hi = two_theta_range
    s_max = np.sin(np.deg2rad(min(hi, 179.9)) / 2.0) / wavelength * 2.0  # 1/d_min
    hmax = [int(np.ceil(s_max * np.linalg.norm(L[i]))) + 1 for i in range(3)]
    hkl = np.array(list(itertools.product(*(range(-m, m + 1) for m in hmax))), dtype=np.int64)
    hkl = hkl[np.any(hkl != 0, axis=1)]
    g = np.linalg.norm(hkl @ recip, axis=1)  # 1/d
    s = g * wavelength / 2.0  # sin θ
    ok = s < 1.0
    hkl, g, s = hkl[ok], g[ok], s[ok]
    tt = np.rad2deg(2.0 * np.arcsin(s))
    keep = (tt >= lo) & (tt <= hi)
    hkl, g, tt = hkl[keep], g[keep], tt[keep]
    inten = _hkl_weight(hkl) * lorentz_polarization(tt) * np.exp(-b_factor * (g / 2.0) ** 2)
    order = np.argsort(tt, kind="stable")
    tt, inten = tt[order], inten[order]
    if tt.size == 0:
        return tt, inten
    # merge coincident reflections (symmetry-equivalent / Friedel pairs)
    new = np.concatenate([[True], np.diff(tt) > merge_tol])
    grp = np.cumsum(new) - 1
    tt_m = tt[new]
    i_m = np.bincount(grp, weights=inten)
    return tt_m, i_m


def pymatgen_peaks(structure, wavelength: float = CU_KA_PYMATGEN, two_theta_range=(2.0, 100.0),
                   calculator=None) -> tuple[np.ndarray, np.ndarray]:
    """Kinematic peak list from pymatgen's XRDCalculator (requires the ``sim`` extra)."""
    if calculator is None:
        from pymatgen.analysis.diffraction.xrd import XRDCalculator

        calculator = XRDCalculator(wavelength=wavelength)
    pat = calculator.get_pattern(structure, scaled=False, two_theta_range=tuple(two_theta_range))
    return np.asarray(pat.x, dtype=np.float64), np.asarray(pat.y, dtype=np.float64)


def render_pattern(two_theta: np.ndarray, intensity: np.ndarray, x: np.ndarray, prof: ProfileConfig | None = None,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Sum of peak profiles on the grid ``x`` (degrees 2θ), float64."""
    prof = prof or ProfileConfig()
    x = np.asarray(x, dtype=np.float64)
    tt = np.asarray(two_theta, dtype=np.float64)
    inten = np.asarray(intensity, dtype=np.float64)
    y = np.zeros_like(x)
    if tt.size:
        fwhm = peak_fwhm(tt, prof)
        step = (x[-1] - x[0]) / max(len(x) - 1, 1)
        for c, a, w in zip(tt, inten, fwhm):
            half = prof.cutoff_fwhm * w
            i0 = max(0, int(np.floor((c - half - x[0]) / step)))
            i1 = min(len(x), int(np.ceil((c + half - x[0]) / step)) + 1)
            if i1 <= i0:
                continue
            d = x[i0:i1] - c
            sig = w * FWHM_TO_SIGMA
            gauss = np.exp(-0.5 * (d / sig) ** 2) / (sig * np.sqrt(2.0 * np.pi))  # unit area: a = integrated
            if prof.kind == "pseudo_voigt":
                lor = (2.0 / (np.pi * w)) / (1.0 + (2.0 * d / w) ** 2)
                shape = prof.eta * lor + (1.0 - prof.eta) * gauss
            else:
                shape = gauss
            y[i0:i1] += a * shape
    m = y.max() if y.size else 0.0
    if prof.background:
        y = y + prof.background * (m if m > 0 else 1.0)
    if prof.normalize_max is not None:
        m = y.max()
        if m > 0:
            y = y * (prof.normalize_max / m)
    if prof.noise_std:
        rng = rng or np.random.default_rng()
        scale = prof.normalize_max if prof.normalize_max is not None else max(m, 1.0)
        y = np.clip(y + rng.normal(0.0, prof.noise_std * scale, y.shape), 0.0, None)
    return y

"""Reflection lists and structure factors for the Production DB v2 forward model (numpy, one crystal at a time).

pymatgen's ``XRDCalculator`` intensity for a reflection h of a deformed cell is
``|sum_j f_j(s) exp(2 pi i h.x_j)|^2 * LP(2theta)`` with s = 1/(2 d). Fractional coordinates x_j do not change under the v2
deformation, so the geometric sums per element, ``G_e(h) = sum_{j in e} exp(2 pi i h.x_j)``, are computed once; only f_e(s),
LP and the peak position depend on the deformed cell. That makes the exact intensity of any deformed cell a cheap,
differentiable function of its metric tensor (``v2_torch.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simxrd_ml.physics.reflections import CU_KA

TT_RANGE = (10.0, 80.0)  # pymatgen two_theta_range used by the generator
MAX_REL_STRAIN = 0.062  # +-5 % axial plus the largest shear contribution, with a margin


def _scattering_params() -> dict:
    import pymatgen.analysis.diffraction.xrd as m

    with open(Path(m.__file__).parent / "atomic_scattering_params.json") as f:
        return json.load(f)


_PARAMS: dict | None = None


def scattering_coefficients(z: int) -> np.ndarray:
    """(n_terms, 2) pymatgen coefficients (a_i, b_i) for f(s) = Z - 41.78214 s^2 sum_i a_i exp(-b_i s^2)."""
    global _PARAMS
    if _PARAMS is None:
        _PARAMS = _scattering_params()
    from pymatgen.core import Element

    return np.asarray(_PARAMS[Element.from_Z(int(z)).symbol], np.float64)


@dataclass
class CrystalFactors:
    """One reference crystal: everything the forward model needs (arrays only; no label information)."""

    lattice: np.ndarray  # (3, 3) rows = a, b, c of the undeformed conventional cell, Angstrom
    hkl: np.ndarray  # (R, 3) int16, one of each Friedel pair
    G: np.ndarray  # (R, E) complex64 geometric structure factors per element
    Z: np.ndarray  # (E,)
    ab: np.ndarray  # (E, 4, 2) scattering coefficients (zero-padded)


def half_space_hkl(lattice: np.ndarray, s_min: float, s_max: float) -> np.ndarray:
    """Integer Miller indices with s_min <= |h B| <= s_max, one per Friedel pair."""
    B = np.linalg.inv(lattice).T  # rows = reciprocal vectors a*, b*, c* (no 2 pi)
    n = np.floor(s_max * np.linalg.norm(lattice, axis=1) + 1e-9).astype(int)
    h = np.stack(np.meshgrid(np.arange(0, n[0] + 1), np.arange(-n[1], n[1] + 1), np.arange(-n[2], n[2] + 1),
                             indexing="ij"), -1).reshape(-1, 3)
    h = h[(h[:, 0] > 0) | ((h[:, 0] == 0) & ((h[:, 1] > 0) | ((h[:, 1] == 0) & (h[:, 2] > 0))))]
    s = np.linalg.norm(h @ B, axis=1)
    return h[(s >= s_min) & (s <= s_max)]


def crystal_factors(lattice, frac, numbers, *, rel_floor: float = 3e-6, wavelength: float = CU_KA,
                    max_reflections: int | None = None) -> CrystalFactors:
    """Reflections that can fall into the 10-80 degree range for any v2 deformation, without (near-)extinct ones.

    rel_floor: drop reflections whose intensity is below this fraction of the strongest one (pymatgen drops < 1e-5)."""
    lattice = np.asarray(lattice, np.float64)
    frac = np.asarray(frac, np.float64)
    numbers = np.asarray(numbers, int)
    s_lo, s_hi = (2 * np.sin(np.radians(t / 2)) / wavelength for t in TT_RANGE)
    h = half_space_hkl(lattice, s_lo * (1 - MAX_REL_STRAIN), s_hi * (1 + MAX_REL_STRAIN))
    Z = np.unique(numbers)
    G = np.empty((len(h), len(Z)), np.complex64)
    for e, z in enumerate(Z):
        x = frac[numbers == z]
        for i in range(0, len(h), 20000):
            G[i:i + 20000, e] = np.exp(2j * np.pi * (h[i:i + 20000] @ x.T)).sum(1)
    ab = np.zeros((len(Z), 4, 2))
    for e, z in enumerate(Z):
        c = scattering_coefficients(z)
        ab[e, : len(c)] = c
    s = np.linalg.norm(h @ np.linalg.inv(lattice).T, axis=1) / 2
    inten = intensities(G, Z, ab, s, wavelength)
    inside = (s >= s_lo / 2) & (s <= s_hi / 2)
    keep = inten > rel_floor * (inten[inside].max() if inside.any() else inten.max())
    if max_reflections is not None and keep.sum() > max_reflections:
        keep &= inten >= np.sort(inten)[-max_reflections]
    return CrystalFactors(lattice, h[keep].astype(np.int16), G[keep], Z, ab)


def intensities(G, Z, ab, s, wavelength: float = CU_KA) -> np.ndarray:
    """pymatgen powder intensities (both Friedel mates) of reflections with s = 1/(2d), clipped to the valid range."""
    s2 = s[:, None] ** 2
    f = Z[None] - 41.78214 * s2 * (ab[None, :, :, 0] * np.exp(-ab[None, :, :, 1] * s2[:, :, None])).sum(-1)
    F2 = np.abs((f * G).sum(1)) ** 2
    th = np.arcsin(np.clip(s * wavelength, 1e-6, 0.999))
    return 2 * F2 * (1 + np.cos(2 * th) ** 2) / (np.sin(th) ** 2 * np.cos(th))

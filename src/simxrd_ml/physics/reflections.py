"""Reference reflections, lattice metric tensors and Laue symmetry (geometry only; no profile simulation).

Conventions: lattice matrices have the lattice vectors as **rows** (pymatgen); the metric tensor is G = L L^T;
spglib rotations R act on fractional column vectors (x' = R x), so G is invariant when R^T G R = G and Miller index
rows transform as h R. A powder pattern depends on a deformed cell only through its metric tensor, and deformed
cells related by a rotation of the reference crystal's Laue group give the same pattern.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CU_KA = 1.54184  # pymatgen "CuKa" (weighted Ka1/Ka2); verified for the Production DB v1 ideal channel


def metric(L: np.ndarray) -> np.ndarray:
    return L @ L.T


def cell_params(G: np.ndarray) -> np.ndarray:
    """(a, b, c, alpha, beta, gamma) from a metric tensor (..., 3, 3); angles in degrees."""
    ln = np.sqrt(np.einsum("...ii->...i", G))
    cos = np.stack([G[..., 1, 2] / (ln[..., 1] * ln[..., 2]), G[..., 0, 2] / (ln[..., 0] * ln[..., 2]),
                    G[..., 0, 1] / (ln[..., 0] * ln[..., 1])], -1)
    return np.concatenate([ln, np.degrees(np.arccos(np.clip(cos, -1, 1)))], -1)


def laue_rotations(structure, symprec: float) -> np.ndarray:
    """Distinct rotation parts of the space group in the lattice basis, with inversion added (Laue group), det=+1 only
    (R and -R act identically on a metric tensor)."""
    import spglib

    cell = (structure.lattice.matrix, structure.frac_coords, [s.specie.Z for s in structure])
    rots = spglib.get_symmetry(cell, symprec=symprec)["rotations"]
    out = {}
    for R in rots:
        R = R if round(np.linalg.det(R)) > 0 else -R
        out[R.tobytes()] = R
    return np.stack(list(out.values())).astype(np.float64)


def laue_rotations_of_cell(lattice, frac, numbers, symprec: float = 1e-3) -> np.ndarray:
    """``laue_rotations`` for a bare cell (lattice rows, fractional coordinates, atomic numbers); identity first."""
    import spglib

    out = {np.eye(3, dtype=int).tobytes(): np.eye(3, dtype=int)}
    sym = spglib.get_symmetry((np.asarray(lattice), np.asarray(frac), np.asarray(numbers)), symprec=symprec)
    for R in sym["rotations"]:
        R = (R if round(np.linalg.det(R)) > 0 else -R).astype(int)
        out[R.tobytes()] = R
    return np.stack(list(out.values())).astype(np.float64)


def orbit(G1: np.ndarray, rots: np.ndarray) -> np.ndarray:
    """Images R^T G1 R of deformed metric tensors (n, 3, 3) under the Laue rotations (m, 3, 3) -> (n, m, 3, 3).

    spglib rotations act on fractional column vectors (x' = R x), so a metric G = L L^T (rows of L are the lattice
    vectors) is invariant when R^T G R = G."""
    return np.einsum("mji,njk,mkl->nmil", rots, G1, rots)


def deform_metric(G0, eps, dang_deg=None):
    """Metric of the cell whose axis lengths are scaled by 1+eps and whose angles are changed by dang (degrees)."""
    p = cell_params(G0)
    ln = p[:3] * (1 + eps)
    ang = np.radians(p[3:] + (0 if dang_deg is None else dang_deg))
    ca, cb, cg = np.cos(ang[..., 0]), np.cos(ang[..., 1]), np.cos(ang[..., 2])
    a, b, c = ln[..., 0], ln[..., 1], ln[..., 2]
    G = np.empty(eps.shape[:-1] + (3, 3))
    G[..., 0, 0], G[..., 1, 1], G[..., 2, 2] = a * a, b * b, c * c
    G[..., 0, 1] = G[..., 1, 0] = a * b * cg
    G[..., 0, 2] = G[..., 2, 0] = a * c * cb
    G[..., 1, 2] = G[..., 2, 1] = b * c * ca
    return G


@dataclass
class ReferenceCrystal:
    """One reference structure in the dataset's cell setting, with its reflections expanded to symmetry members."""

    structure_index: int
    G0: np.ndarray  # (3, 3) symmetry-exact reference metric
    rots: np.ndarray  # (m, 3, 3) Laue rotations (det +1)
    two_theta: np.ndarray  # (P,) merged reference peaks, degrees
    intensity: np.ndarray  # (P,) scaled to max 100
    hkl: np.ndarray  # (R, 3) every symmetry member of every family (Friedel pairs merged)
    peak: np.ndarray  # (R,) index of the merged peak each member belongs to
    weight: np.ndarray  # (R,) intensity share of each member (peak intensity split equally over its members)

    @property
    def d0(self) -> np.ndarray:
        return d_spacing(self.hkl, self.G0)


def d_spacing(hkl: np.ndarray, G: np.ndarray) -> np.ndarray:
    """d_hkl for Miller rows (R, 3) and metric tensor(s) (..., 3, 3) -> (..., R)."""
    return 1.0 / np.sqrt(np.einsum("ri,...ij,rj->...r", hkl, np.linalg.inv(G), hkl))


def axis_sensitivity(hkl: np.ndarray, G0: np.ndarray) -> np.ndarray:
    """d(eps_hkl)/d(eps_axis) at zero strain for axis-length strains at fixed cell angles, shape (R, 3).

    eps_hkl = d'/d - 1. With G' = D G0 D, D = diag(1 + eps): eps_hkl ~= sum_i w_i eps_i, w_i = d^2 h_i (G0^-1 h)_i,
    and sum_i w_i = 1 (an isotropic strain moves every reflection equally)."""
    Gi = np.linalg.inv(G0)
    d2 = 1.0 / np.einsum("ri,ij,rj->r", hkl, Gi, hkl)
    return d2[:, None] * hkl * (hkl @ Gi)


def load_reference_crystals(structures_json: str | Path, lattices: dict[int, np.ndarray], *, symprec: float = 1e-3,
                            two_theta_range=(10.0, 79.98), wavelength: float = CU_KA,
                            rel_tol: float = 1e-3) -> dict[int, ReferenceCrystal]:
    """Reference crystals for the structures whose stored description can be put in the dataset's cell setting.

    ``lattices`` maps structure_index -> reference lattice matrix from the dataset. A structure is returned only if
    spglib's refined cell has the same metric tensor as the dataset lattice to ``rel_tol``; others are skipped
    rather than guessed (their hkl axes would not correspond to the dataset's axis labels)."""
    import warnings

    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    raw = json.load(gzip.open(structures_json))
    calc = XRDCalculator(wavelength=wavelength)
    out: dict[int, ReferenceCrystal] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for si, L in lattices.items():
            if str(si) not in raw:
                continue
            try:
                ref = SpacegroupAnalyzer(Structure.from_dict(raw[str(si)]), symprec=symprec).get_refined_structure()
            except Exception:  # noqa: BLE001
                continue
            G0, Gd = metric(ref.lattice.matrix), metric(np.asarray(L, np.float64))
            if np.abs(G0 - Gd).max() > rel_tol * np.abs(Gd).max():
                continue
            rots = laue_rotations(ref, symprec)
            if np.abs(orbit(G0[None], rots)[0] - G0).max() > 1e-6 * np.abs(G0).max():
                raise RuntimeError(f"structure {si}: symmetry operations do not preserve the reference metric")
            pat = calc.get_pattern(ref, scaled=True, two_theta_range=two_theta_range)
            hkl, peak, weight = [], [], []
            for k, (inten, fams) in enumerate(zip(pat.y, pat.hkls)):
                mult = np.array([f["multiplicity"] for f in fams], float)
                for f, share in zip(fams, mult / mult.sum()):
                    h = np.array(f["hkl"], float)
                    h = h[[0, 1, 3]] if len(h) == 4 else h
                    members = np.unique(np.round(h @ rots), axis=0)
                    keep = {}
                    for m in members:  # merge Friedel pairs
                        key = tuple(m) if tuple(m) > tuple(-m) else tuple(-m)
                        keep[key] = np.array(key)
                    members = np.stack(list(keep.values()))
                    hkl.append(members)
                    peak += [k] * len(members)
                    weight += [inten * share / len(members)] * len(members)
            out[si] = ReferenceCrystal(si, G0, rots, np.asarray(pat.x), np.asarray(pat.y), np.concatenate(hkl),
                                       np.array(peak), np.array(weight))
    return out


def crystal_from_cell(si: int, lattice, frac, numbers, *, symprec: float = 1e-3,
                      two_theta_range=(10.0, 79.98), wavelength: float = CU_KA) -> ReferenceCrystal:
    """Reference crystal directly in the dataset's cell setting (Production DB v2 ships that cell).

    Intensities are exact pymatgen structure-factor intensities; reflections of equal d-spacing are merged peaks."""
    from simxrd_ml.simulation.v2_crystal import crystal_factors, intensities

    cf = crystal_factors(lattice, frac, numbers, wavelength=wavelength)
    G0 = metric(cf.lattice)
    rots = laue_rotations_of_cell(cf.lattice, frac, numbers, symprec)
    if np.abs(orbit(G0[None], rots)[0] - G0).max() > 5e-3 * np.abs(G0).max():
        raise RuntimeError(f"structure {si}: symmetry operations do not preserve the reference metric")
    s = 0.5 / d_spacing(cf.hkl.astype(float), G0)
    tt = 2 * np.degrees(np.arcsin(np.clip(s * wavelength, 0, 1)))
    ok = (tt >= two_theta_range[0]) & (tt <= two_theta_range[1])
    hkl, tt, inten = cf.hkl[ok].astype(float), tt[ok], intensities(cf.G, cf.Z, cf.ab, s, wavelength)[ok]
    o = np.argsort(tt, kind="stable")
    hkl, tt, inten = hkl[o], tt[o], inten[o]
    peak = np.concatenate([[0], np.cumsum(np.diff(tt) > 1e-4)]).astype(int) if len(tt) else np.zeros(0, int)
    ptt = np.array([tt[peak == k].mean() for k in range(peak.max() + 1)]) if len(tt) else tt
    pin = np.bincount(peak, inten)
    scale = 100.0 / pin.max()
    return ReferenceCrystal(si, G0, rots, ptt, pin * scale, hkl, peak, inten * scale)


def crystals_from_cells(cells: dict[int, dict]) -> dict[int, ReferenceCrystal]:
    """``crystal_from_cell`` for {structure_index: {lattice, frac, numbers}}."""
    return {int(i): crystal_from_cell(int(i), c["lattice"], c["frac"], c["numbers"]) for i, c in cells.items()}


CELL_PARAMS = ("ln_a", "ln_b", "ln_c", "alpha", "beta", "gamma")


def cell_sensitivity(hkl: np.ndarray, G0: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """d(eps_hkl)/d(ln a, ln b, ln c, alpha, beta, gamma [rad]) at zero deformation, shape (R, 6).

    eps_hkl = d'/d - 1 is what a reflection's displacement measures; this Jacobian says which cell parameters a
    reflection is sensitive to. Central differences on the exact d-spacing formula."""
    d0 = d_spacing(hkl, G0)
    J = np.empty((len(hkl), 6))
    for j in range(6):
        eps, dang = np.zeros((2, 3)), np.zeros((2, 3))
        if j < 3:
            eps[0, j], eps[1, j] = h, -h
        else:
            dang[0, j - 3], dang[1, j - 3] = np.degrees(h), -np.degrees(h)
        d = d_spacing(hkl, deform_metric(G0, eps, dang))
        J[:, j] = (d[0] - d[1]) / (2 * h * d0)
    return J


def select_reflections(c: ReferenceCrystal, max_reflections: int) -> np.ndarray:
    """Indices of the member reflections of the strongest merged peaks, whole peaks first, at most max_reflections."""
    order = np.argsort(-c.intensity, kind="stable")
    keep: list[int] = []
    for k in order:
        members = np.flatnonzero(c.peak == k)
        if len(keep) + len(members) > max_reflections:
            if not keep:
                keep = members[:max_reflections].tolist()
            break
        keep += members.tolist()
    return np.array(keep, dtype=np.int64)


def orbit_cells(c: ReferenceCrystal, eps: np.ndarray, dang_deg: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Symmetry-equivalent descriptions of deformed cells.

    eps (n, 3) axis-length strains and dang_deg (n, 3) cell-angle changes -> (eps_img, dang_img), each (n, m, 3):
    the same deformed crystal described in every axis choice the reference's Laue group allows."""
    p0 = cell_params(c.G0)
    img = cell_params(orbit(deform_metric(c.G0, np.asarray(eps, np.float64), dang_deg), c.rots))
    return img[..., :3] / p0[:3] - 1.0, img[..., 3:] - p0[3:]

"""Lattice-derived strain quantities and their conventions.

Lattice matrices follow the pymatgen convention: **rows are the lattice vectors** a, b, c (Å), shape
(..., 3, 3). The deformation gradient F maps reference to deformed *column* vectors, a' = F a, which in
row form is ``L1 = L0 @ F.T``.

Quantities (do not conflate them):

* **lattice-axis strain** e_i = |a_i'| / |a_i| - 1 (i = a, b, c): signed, dimensionless. This is what
  Production DB v1 stores as strain_a/b/c.
* **lattice-axis RMS strain** sqrt(mean(e_i²)): nonnegative scalar, loses the tensile/compressive sign and
  the axis identity. Production DB v1 target ``strain_rms``.
* **hydrostatic (volumetric) strain** (V'/V)^(1/3) - 1: isotropic part only.
* **diffraction-plane (directional) strain** ε_hkl = d'_hkl / d_hkl - 1: what a single Bragg peak shift
  measures (via Δ2θ ≈ -2 ε_hkl tan θ).
* **Green–Lagrange strain tensor** E = ½(FᵀF - I): rotation invariant, expressed in the reference
  Cartesian frame of L0. To compare tensors across structures, express L0 in a *canonical frame*
  (``canonical_frame``: a ∥ x, b in the xy-plane, right-handed), otherwise components are frame dependent.
* **microstrain** (inhomogeneous strain distribution → peak broadening) is *not* a lattice-geometry
  quantity and cannot be derived from before/after lattice matrices.
"""

from __future__ import annotations

import numpy as np

AXES = ("a", "b", "c")
VOIGT_ORDER = ("xx", "yy", "zz", "yz", "xz", "xy")  # tensor components (not engineering shear)


def _as_lattices(L: np.ndarray) -> np.ndarray:
    L = np.asarray(L, dtype=np.float64)
    if L.shape[-2:] != (3, 3):
        raise ValueError(f"Lattice matrices must have shape (..., 3, 3), got {L.shape}")
    return L


def axis_lengths(L: np.ndarray) -> np.ndarray:
    return np.linalg.norm(_as_lattices(L), axis=-1)


def lattice_axis_strains(L0: np.ndarray, L1: np.ndarray) -> np.ndarray:
    """Signed relative axis-length change, shape (..., 3)."""
    return axis_lengths(L1) / axis_lengths(L0) - 1.0


def rms_strain(axis_strains: np.ndarray) -> np.ndarray:
    e = np.asarray(axis_strains, dtype=np.float64)
    return np.sqrt(np.mean(e**2, axis=-1))


def lattice_angles(L: np.ndarray) -> np.ndarray:
    """(alpha, beta, gamma) in degrees."""
    L = _as_lattices(L)
    a, b, c = L[..., 0, :], L[..., 1, :], L[..., 2, :]

    def ang(u, v):
        cosv = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
        return np.degrees(np.arccos(np.clip(cosv, -1, 1)))

    return np.stack([ang(b, c), ang(a, c), ang(a, b)], axis=-1)


def deformation_gradient(L0: np.ndarray, L1: np.ndarray) -> np.ndarray:
    """F such that L1 = L0 @ F.T (rows are lattice vectors)."""
    L0, L1 = _as_lattices(L0), _as_lattices(L1)
    Ft = np.linalg.solve(L0, L1)  # L0 @ Ft = L1
    return np.swapaxes(Ft, -1, -2)


def green_lagrange(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=np.float64)
    eye = np.broadcast_to(np.eye(3), F.shape)
    return 0.5 * (np.swapaxes(F, -1, -2) @ F - eye)


def small_strain(F: np.ndarray) -> np.ndarray:
    """Infinitesimal strain ½(F + Fᵀ) - I (not rotation invariant for finite rotations)."""
    F = np.asarray(F, dtype=np.float64)
    return 0.5 * (F + np.swapaxes(F, -1, -2)) - np.eye(3)


def tensor_to_voigt(E: np.ndarray) -> np.ndarray:
    """Symmetric tensor -> [xx, yy, zz, yz, xz, xy] (tensor shear, not engineering 2ε)."""
    E = np.asarray(E)
    return np.stack([E[..., 0, 0], E[..., 1, 1], E[..., 2, 2], E[..., 1, 2], E[..., 0, 2], E[..., 0, 1]], axis=-1)


def voigt_to_tensor(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    E = np.zeros(v.shape[:-1] + (3, 3))
    E[..., 0, 0], E[..., 1, 1], E[..., 2, 2] = v[..., 0], v[..., 1], v[..., 2]
    E[..., 1, 2] = E[..., 2, 1] = v[..., 3]
    E[..., 0, 2] = E[..., 2, 0] = v[..., 4]
    E[..., 0, 1] = E[..., 1, 0] = v[..., 5]
    return E


def canonical_frame(L: np.ndarray) -> np.ndarray:
    """Rotate lattice rows into the standard frame: a ∥ x, b in xy-plane, c with positive z.

    Uses a QR decomposition of Lᵀ (Lᵀ = Q R  ⇒  canonical L = Rᵀ with sign fixes). Preserves lengths,
    angles and handedness (for right-handed input).
    """
    L = _as_lattices(L)
    Q, R = np.linalg.qr(np.swapaxes(L, -1, -2))
    s = np.sign(np.diagonal(R, axis1=-2, axis2=-1))
    s = np.where(s == 0, 1.0, s)
    R = R * s[..., :, None]
    return np.swapaxes(R, -1, -2)


def green_lagrange_canonical(L0: np.ndarray, L1: np.ndarray) -> np.ndarray:
    """Green–Lagrange tensor in the canonical frame of the reference lattice."""
    return green_lagrange(deformation_gradient(canonical_frame(L0), L1))


def hydrostatic_strain(L0: np.ndarray, L1: np.ndarray) -> np.ndarray:
    v0 = np.abs(np.linalg.det(_as_lattices(L0)))
    v1 = np.abs(np.linalg.det(_as_lattices(L1)))
    return np.cbrt(v1 / v0) - 1.0


def d_spacing(L: np.ndarray, hkl: np.ndarray) -> np.ndarray:
    """d_hkl = 1 / |h · G*| with the crystallographic reciprocal lattice (no 2π). hkl: (..., 3)."""
    L = _as_lattices(L)
    recip = np.swapaxes(np.linalg.inv(L), -1, -2)  # rows are reciprocal vectors a*, b*, c*
    g = np.asarray(hkl, dtype=np.float64) @ recip
    return 1.0 / np.linalg.norm(g, axis=-1)


def plane_strain(L0: np.ndarray, L1: np.ndarray, hkl: np.ndarray) -> np.ndarray:
    """Directional diffraction-plane strain ε_hkl = d1/d0 - 1."""
    return d_spacing(L1, hkl) / d_spacing(L0, hkl) - 1.0


def apply_axis_strain(L0: np.ndarray, axis_strain: np.ndarray) -> np.ndarray:
    """Scale each lattice vector by (1 + e_i), keeping angles fixed (Production DB v1 style, shear=0)."""
    L0 = _as_lattices(L0)
    e = np.asarray(axis_strain, dtype=np.float64)
    return L0 * (1.0 + e)[..., :, None]


def strain_labels(L0: np.ndarray, L1: np.ndarray) -> dict[str, np.ndarray]:
    """All lattice-derived labels used in this project (vectorised)."""
    e = lattice_axis_strains(L0, L1)
    E = green_lagrange_canonical(L0, L1)
    out = {
        "strain_a": e[..., 0],
        "strain_b": e[..., 1],
        "strain_c": e[..., 2],
        "strain_rms": rms_strain(e),
        "hydrostatic_strain": hydrostatic_strain(L0, L1),
    }
    ang0, ang1 = lattice_angles(L0), lattice_angles(L1)
    for i, k in enumerate(("delta_alpha", "delta_beta", "delta_gamma")):
        out[k] = ang1[..., i] - ang0[..., i]
    v = tensor_to_voigt(E)
    for i, k in enumerate(VOIGT_ORDER):
        out[f"gl_{k}"] = v[..., i]
    return out

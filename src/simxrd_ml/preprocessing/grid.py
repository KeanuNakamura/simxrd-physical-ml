"""Angular grids, resampling with explicit coverage masks, and wavelength conversion.

Conventions
-----------
* Angles are 2θ in **degrees** at the API boundary; trigonometry is done in radians internally.
* A resampled pattern is always returned together with a boolean ``observed`` mask on the destination
  grid. ``observed[i]`` is True iff destination point i lies inside the closed source interval. Points
  outside are *unobserved*: interpolation never extrapolates, and the fill value used there is a
  modelling choice, not reconstructed diffraction information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

GRID_REL_TOL = 1e-6


@dataclass(frozen=True)
class AngularGrid:
    """Uniform 2θ grid: values = start + step * arange(n) (degrees)."""

    start: float
    step: float
    n: int

    def __post_init__(self) -> None:
        if self.n < 2:
            raise ValueError("AngularGrid needs at least 2 points")
        if not (self.step > 0 and np.isfinite(self.step) and np.isfinite(self.start)):
            raise ValueError(f"Invalid grid start/step: {self.start}, {self.step}")

    @property
    def values(self) -> np.ndarray:
        return self.start + self.step * np.arange(self.n, dtype=np.float64)

    @property
    def stop(self) -> float:
        """Last grid value (inclusive)."""
        return float(self.start + self.step * (self.n - 1))

    @classmethod
    def from_range(cls, start: float, stop_exclusive: float, step: float) -> AngularGrid:
        """Mimic ``np.arange(start, stop_exclusive, step)`` length robustly."""
        n = int(np.floor((stop_exclusive - start) / step - 1e-9)) + 1
        return cls(float(start), float(step), n)

    @classmethod
    def from_values(cls, x: np.ndarray, rel_tol: float = GRID_REL_TOL) -> AngularGrid:
        x = validate_coordinates(x)
        d = np.diff(x)
        step = float(np.mean(d))
        if np.max(np.abs(d - step)) > rel_tol * max(abs(step), 1e-12) * 1e3:
            raise ValueError("Coordinates are not uniformly spaced; use resample_pattern with raw x values")
        return cls(float(x[0]), step, len(x))

    def to_dict(self) -> dict:
        return {"start": self.start, "step": self.step, "n": self.n, "stop_inclusive": self.stop}


# Pretrained-grid constants from the upstream generator (training/mp_full/generate_augmented_data.py:
# TWO_THETA_MIN, TWO_THETA_MAX, TWO_THETA_STEP = 5.0, 90.0, 0.01 and np.arange). The number of points
# is cross-checked against the checkpoint (lin_xrd.in_features) in backbones.encoder.
PRETRAINED_GRID = AngularGrid.from_range(5.0, 90.0, 0.01)  # 8500 pts, 5.00..89.99
# Production DB v1 grid as documented by the collaborator (live_demo_model_c.py: 10.0 + arange(3500)*0.02).
PRODUCTION_V1_GRID = AngularGrid(10.0, 0.02, 3500)  # 10.00..79.98


def validate_coordinates(x: np.ndarray) -> np.ndarray:
    """Return float64 coordinates; raise on nonfinite, duplicate or unsorted values."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("Coordinates must be a 1-D array with >= 2 values")
    if not np.all(np.isfinite(x)):
        raise ValueError("Coordinates contain nonfinite values")
    d = np.diff(x)
    if np.any(d == 0):
        raise ValueError("Coordinates contain duplicate values")
    if np.any(d < 0):
        raise ValueError("Coordinates are not sorted ascending (use sort_pattern first)")
    return x


def sort_pattern(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort (x, y) by x; raise on duplicate x (ambiguous intensities)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[..., order]
    if np.any(np.diff(xs) == 0):
        raise ValueError("Duplicate 2θ coordinates; cannot resolve intensities unambiguously")
    return xs, ys


def coverage_mask(src_x: np.ndarray, dst_x: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """True where dst lies inside [src_min, src_max] (inclusive, with float tolerance)."""
    lo, hi = float(src_x[0]), float(src_x[-1])
    span = max(hi - lo, 1e-12)
    return (dst_x >= lo - tol * span) & (dst_x <= hi + tol * span)


def resample_pattern(
    y: np.ndarray,
    src_x: np.ndarray,
    dst_x: np.ndarray,
    method: str = "linear",
    fill_value: float = 0.0,
    nonfinite: str = "raise",
) -> tuple[np.ndarray, np.ndarray]:
    """Resample intensities ``y[..., len(src_x)]`` onto ``dst_x``.

    method: 'linear' (exact for piecewise-linear signals) or 'pchip' (shape preserving, monotone between
    samples, no overshoot -> never creates negative intensity from nonnegative data).
    Returns (y_dst float64, observed mask bool[len(dst_x)]).
    """
    src_x = validate_coordinates(src_x)
    dst_x = np.asarray(dst_x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.shape[-1] != src_x.size:
        raise ValueError(f"Intensity length {y.shape[-1]} != number of coordinates {src_x.size}")
    if not np.all(np.isfinite(y)):
        if nonfinite == "raise":
            raise ValueError("Intensities contain nonfinite values")
        if nonfinite == "zero":
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            raise ValueError(f"Unknown nonfinite policy '{nonfinite}'")
    mask = coverage_mask(src_x, dst_x)
    out = np.full(y.shape[:-1] + (dst_x.size,), float(fill_value), dtype=np.float64)
    xq = np.clip(dst_x[mask], src_x[0], src_x[-1])
    if method == "linear":
        flat = y.reshape(-1, src_x.size)
        res = np.stack([np.interp(xq, src_x, row) for row in flat]) if flat.shape[0] else flat[:, :0]
        out[..., mask] = res.reshape(y.shape[:-1] + (xq.size,))
    elif method == "pchip":
        interp = PchipInterpolator(src_x, y, axis=-1, extrapolate=False)
        out[..., mask] = interp(xq)
    else:
        raise ValueError(f"Unknown interpolation method '{method}'")
    return out, mask


# ----------------------------------------------------------------------------------------------------
# Wavelength conversion (reciprocal-space / d-spacing preserving)
# ----------------------------------------------------------------------------------------------------
CU_KA_PYMATGEN = 1.54184  # pymatgen XRDCalculator 'CuKa' (weighted Kα1/Kα2) used by the upstream simulator
CU_KA1 = 1.54056  # Cu Kα1 (paper uses 1.5406 Å for the bispectrum k_max)


def two_theta_to_q(two_theta_deg: np.ndarray, wavelength: float) -> np.ndarray:
    """Scattering vector magnitude Q = 4π sin θ / λ (Å⁻¹)."""
    theta = np.deg2rad(np.asarray(two_theta_deg, dtype=np.float64)) / 2.0
    return 4.0 * np.pi * np.sin(theta) / wavelength


def q_to_two_theta(q: np.ndarray, wavelength: float) -> np.ndarray:
    """Inverse of two_theta_to_q. NaN where |Qλ/4π| > 1 (not reachable at this wavelength)."""
    s = np.asarray(q, dtype=np.float64) * wavelength / (4.0 * np.pi)
    out = np.full_like(s, np.nan)
    ok = np.abs(s) <= 1.0
    out[ok] = np.rad2deg(2.0 * np.arcsin(s[ok]))
    return out


def lorentz_polarization(two_theta_deg: np.ndarray) -> np.ndarray:
    """Unpolarized-beam Lorentz-polarization factor (1+cos²2θ)/(sin²θ cosθ), as in pymatgen."""
    tt = np.deg2rad(np.asarray(two_theta_deg, dtype=np.float64))
    th = tt / 2.0
    return (1.0 + np.cos(tt) ** 2) / (np.sin(th) ** 2 * np.cos(th))


def convert_wavelength(
    two_theta_deg: np.ndarray,
    intensity: np.ndarray,
    wavelength_src: float,
    wavelength_dst: float,
    lp_correction: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a pattern measured at wavelength_src to the 2θ coordinates it would have at wavelength_dst.

    Peak positions are preserved in d-spacing (Bragg: λ = 2 d sin θ), i.e. sin θ' = (λ'/λ) sin θ. This is
    a *coordinate* transform; it does not change peak widths in reciprocal space and, unless
    ``lp_correction`` is set, does not re-weight intensities for the angle-dependent Lorentz-polarization
    factor. Absorption, Debye-Waller and instrument effects are not modelled. Points that become
    unreachable (|sin θ'| > 1) are dropped. Returns new (two_theta', intensity') with sorted coordinates.
    """
    x = validate_coordinates(two_theta_deg)
    y = np.asarray(intensity, dtype=np.float64)
    q = two_theta_to_q(x, wavelength_src)
    x_new = q_to_two_theta(q, wavelength_dst)
    ok = np.isfinite(x_new) & (x_new > 0) & (x_new < 180)
    y_new = y[..., ok]
    if lp_correction:
        y_new = y_new * (lorentz_polarization(x_new[ok]) / lorentz_polarization(x[ok]))
    return x_new[ok], y_new

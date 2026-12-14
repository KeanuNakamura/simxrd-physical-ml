"""Bragg-law relations between lattice strain and diffraction peak positions (radians internally).

Exact:   sin θ' = sin θ / (1 + ε_hkl)              (λ fixed, d' = d (1 + ε_hkl))
Small-ε: Δ(2θ) ≈ -2 ε_hkl tan θ                     (Δ(2θ) in radians)

ε_hkl is the *directional* plane strain of the reflection, not the lattice-axis RMS strain.
"""

from __future__ import annotations

import numpy as np


def theta_rad(two_theta_deg: np.ndarray) -> np.ndarray:
    return np.deg2rad(np.asarray(two_theta_deg, dtype=np.float64)) / 2.0


def shift_exact_deg(two_theta_deg: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Exact Δ(2θ) in degrees for plane strain eps (NaN if unreachable)."""
    th = theta_rad(two_theta_deg)
    s = np.sin(th) / (1.0 + np.asarray(eps, dtype=np.float64))
    th1 = np.where(np.abs(s) <= 1, np.arcsin(np.clip(s, -1, 1)), np.nan)
    return np.rad2deg(2.0 * (th1 - th))


def shift_small_deg(two_theta_deg: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """First-order Δ(2θ) = -2 ε tan θ, converted to degrees."""
    return np.rad2deg(-2.0 * np.asarray(eps, dtype=np.float64) * np.tan(theta_rad(two_theta_deg)))


def strain_from_peak_pair(two_theta0_deg: np.ndarray, two_theta1_deg: np.ndarray) -> np.ndarray:
    """Exact plane strain from a matched peak pair: ε = sin θ0 / sin θ1 - 1."""
    return np.sin(theta_rad(two_theta0_deg)) / np.sin(theta_rad(two_theta1_deg)) - 1.0


def fit_uniform_strain(two_theta_deg: np.ndarray, shift_deg: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Weighted least-squares ε for Δ(2θ)_rad = -2 ε tan θ (single isotropic strain, through origin)."""
    x = -2.0 * np.tan(theta_rad(two_theta_deg))
    y = np.deg2rad(np.asarray(shift_deg, dtype=np.float64))
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=np.float64)
    den = np.sum(w * x * x)
    return float(np.sum(w * x * y) / den) if den > 0 else 0.0


def warp_pattern_for_strain(two_theta_deg: np.ndarray, y: np.ndarray, eps: float) -> np.ndarray:
    """Pattern a *uniformly* strained (all ε_hkl = eps) crystal would show, sampled on the same grid.

    Intensity at 2θ' corresponds to the unstrained intensity at sin θ = (1 + eps) sin θ'. Linear
    interpolation; zero outside the source range. Ignores LP-factor and width changes (second order).
    """
    x = np.asarray(two_theta_deg, dtype=np.float64)
    s = (1.0 + eps) * np.sin(theta_rad(x))
    src = np.where(np.abs(s) <= 1, np.rad2deg(2.0 * np.arcsin(np.clip(s, -1, 1))), np.inf)
    return np.interp(src, x, y, left=0.0, right=0.0)

"""Geometry of reference reflections, symmetry orbits and the symmetry-aware loss (no dataset needed)."""

import numpy as np
import pytest
import torch

from simxrd_ml.physics.reflections import (
    ReferenceCrystal,
    axis_sensitivity,
    cell_params,
    cell_sensitivity,
    d_spacing,
    deform_metric,
    orbit,
    orbit_cells,
)
from simxrd_ml.training.trainer import orbit_min_loss

CUBIC_ROTS = np.array([np.eye(3), [[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
                       [[0, 1, 0], [1, 0, 0], [0, 0, -1]], [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
                       [[0, 0, 1], [0, -1, 0], [1, 0, 0]]], dtype=float)


def _crystal(G0, rots):
    hkl = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 2, 3]])
    return ReferenceCrystal(0, G0, rots, np.zeros(5), np.ones(5), hkl, np.arange(5), np.ones(5))


def test_sensitivity_matches_finite_strain_and_sums_to_one():
    G0 = deform_metric(np.diag([16.0, 25.0, 36.0]), np.zeros(3), np.array([0.0, 12.0, 0.0]))  # monoclinic
    hkl = np.array([[1.0, 0, 0], [1, 1, 0], [2, -1, 3], [0, 0, 2]])
    w = axis_sensitivity(hkl, G0)
    assert np.allclose(w.sum(1), 1.0)
    J = cell_sensitivity(hkl, G0)
    assert np.allclose(J[:, :3], w, atol=1e-5)
    eps = np.array([1e-4, -2e-4, 3e-4])
    exact = d_spacing(hkl, deform_metric(G0, eps)) / d_spacing(hkl, G0) - 1
    assert np.allclose(exact, w @ eps, atol=1e-7)


def test_cubic_orbit_permutes_axes_and_keeps_d_spacings():
    c = _crystal(np.eye(3) * 16.0, CUBIC_ROTS)
    eps = np.array([[0.01, -0.005, 0.002]])
    e_img, d_img = orbit_cells(c, eps)
    assert np.allclose(d_img, 0, atol=1e-9)
    assert len(np.unique(np.round(e_img[0], 9), axis=0)) == 6
    assert np.allclose(np.sort(e_img[0], axis=1), np.sort(eps[0]))
    # the set of d-spacings of a symmetry family is the same for every image
    G = orbit(deform_metric(c.G0, eps), c.rots)[0]
    fam = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    ref = np.sort(d_spacing(fam, G[0]))
    assert all(np.allclose(np.sort(d_spacing(fam, g)), ref) for g in G)


def test_orthorhombic_shear_sign_is_ambiguous():
    rots = np.array([np.diag(v) for v in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1])], dtype=float)
    c = _crystal(np.diag([16.0, 25.0, 36.0]), rots)
    e_img, d_img = orbit_cells(c, np.array([[0.01, 0.0, -0.01]]), np.array([[0.5, -0.3, 0.2]]))
    assert np.allclose(e_img[0], [0.01, 0.0, -0.01])
    assert len(np.unique(np.round(d_img[0], 8), axis=0)) == 4
    assert np.allclose(np.abs(d_img[0]), [0.5, 0.3, 0.2])
    assert np.allclose(cell_params(c.G0)[3:], 90.0)


def test_orbit_min_loss_is_zero_on_any_equivalent_label():
    orb = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 1.0, 2.0], [2.0, 3.0, 1.0]]])
    mask, w = torch.ones(1, 3, dtype=torch.bool), torch.ones(3)
    for m in range(3):
        assert orbit_min_loss({"pred": orb[:, m]}, orb, mask, "mse", w).item() == pytest.approx(0.0)
    mean = orbit_min_loss({"pred": orb.mean(1)}, orb, mask, "mse", w).item()
    assert mean == pytest.approx(2.0 / 3.0)  # the orbit mean is NOT a valid answer
    with pytest.raises(ValueError):
        orbit_min_loss({"pred": orb[:, 0]}, orb, mask, "gaussian_nll", w)

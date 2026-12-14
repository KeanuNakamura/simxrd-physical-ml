import numpy as np
import pytest

from simxrd_ml.data.simulate import ProfileConfig, lattice_only_peaks, render_pattern
from simxrd_ml.physics.alignment import FEATURE_NAMES, global_scan, match_peaks, pair_features
from simxrd_ml.physics.bragg import (
    fit_uniform_strain,
    shift_exact_deg,
    shift_small_deg,
    strain_from_peak_pair,
)
from simxrd_ml.physics.strain import (
    apply_axis_strain,
    d_spacing,
    deformation_gradient,
    green_lagrange,
    green_lagrange_canonical,
    hydrostatic_strain,
    lattice_axis_strains,
    plane_strain,
    rms_strain,
    strain_labels,
    tensor_to_voigt,
    voigt_to_tensor,
)
from simxrd_ml.preprocessing.grid import PRODUCTION_V1_GRID

L0 = np.array([[4.1, 0, 0], [0.3, 5.2, 0], [0.4, -0.2, 6.3]])


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_axis_strain_labels():
    e = np.array([0.004, -0.002, 0.001])
    L1 = apply_axis_strain(L0, e)
    assert np.allclose(lattice_axis_strains(L0, L1), e)
    assert np.isclose(rms_strain(e), np.sqrt(np.mean(e**2)))
    lab = strain_labels(L0[None], L1[None])
    assert np.isclose(lab["strain_rms"][0], np.sqrt(np.mean(e**2)))
    # scaling lattice vectors keeps the cell angles (Production DB v1: shear = 0)
    assert np.allclose([lab["delta_alpha"][0], lab["delta_beta"][0], lab["delta_gamma"][0]], 0, atol=1e-9)


def test_zero_strain_is_exact_zero():
    lab = strain_labels(L0[None], L0[None].copy())
    for k in ("strain_rms", "strain_a", "hydrostatic_strain"):
        assert lab[k][0] == 0.0


def test_green_lagrange_identity_and_rotation_invariance():
    F = deformation_gradient(L0, L0)
    assert np.allclose(green_lagrange(F), 0, atol=1e-12)
    L1 = apply_axis_strain(L0, np.array([0.01, 0.0, -0.005]))
    E1 = green_lagrange_canonical(L0, L1)
    E2 = green_lagrange_canonical(L0 @ rot(0.3).T, L1 @ rot(-1.1).T)  # rigid rotations of either frame
    assert np.allclose(E1, E2, atol=1e-10)


def test_voigt_roundtrip():
    E = np.array([[1, 4, 5], [4, 2, 6], [5, 6, 3]], float) * 1e-3
    assert np.allclose(voigt_to_tensor(tensor_to_voigt(E)), E)


def test_hydrostatic_and_plane_strain():
    L1 = L0 * 1.003
    assert np.isclose(hydrostatic_strain(L0, L1), 0.003)
    assert np.allclose(plane_strain(L0, L1, np.array([[1, 0, 0], [1, 1, 1], [2, -1, 3]])), 0.003)
    assert np.all(d_spacing(L0, np.array([[1, 0, 0]])) > 0)


def test_bragg_shift_relations():
    tt = np.array([20.0, 45.0, 75.0])
    eps = 1e-3
    ex, sm = shift_exact_deg(tt, eps), shift_small_deg(tt, eps)
    assert np.all(ex < 0) and np.allclose(ex, sm, rtol=5e-3)
    assert np.allclose(strain_from_peak_pair(tt, tt + ex), eps)
    assert np.isclose(fit_uniform_strain(tt, sm), eps)


@pytest.fixture(scope="module")
def rendered_pair():
    x = PRODUCTION_V1_GRID.values
    prof = ProfileConfig(normalize_max=100.0)
    L = np.diag([4.0, 4.4, 5.1])
    eps = 0.003
    tt0, I0 = lattice_only_peaks(L)
    tt1, I1 = lattice_only_peaks(L * (1 + eps))
    y0 = render_pattern(tt0, I0, x, prof)
    y1 = render_pattern(tt1, I1, x, prof)
    return x, y0, y1, eps


def test_global_scan_recovers_hydrostatic(rendered_pair):
    x, y0, y1, eps = rendered_pair
    g = global_scan(x, y0, y1)
    assert abs(g["eps"] - eps) < 2e-4


def test_peak_matching_recovers_hydrostatic(rendered_pair):
    x, y0, y1, eps = rendered_pair
    m = match_peaks(x, y0, y1)
    assert m["eps"].size >= 3
    assert abs(np.median(m["eps"]) - eps) < 3e-4


def test_pair_features_identical_patterns(rendered_pair):
    x, y0, _, _ = rendered_pair
    f = pair_features(x, y0, y0.copy())
    assert f.shape == (len(FEATURE_NAMES),)
    assert abs(f[FEATURE_NAMES.index("global_eps")]) < 1e-4
    assert f[FEATURE_NAMES.index("intensity_l1")] == 0.0

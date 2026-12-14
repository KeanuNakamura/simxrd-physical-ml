"""The surrogate simulator must equal pysimxrd's algorithm (when pysimxrd is installed)."""

import numpy as np
import pytest

from simxrd_ml.simulation.pysimxrd_profile import (
    GRID,
    PysimxrdParams,
    combined_peak_fast,
    ideal_pattern,
    perturbed_pattern,
    strain_lattice,
)


def _widths(mu):
    G = 0.888 * 1.54184 / (20 * np.cos(np.radians(mu / 2)))
    return G / 2 + 1e-10, G**2 / (8 * np.sqrt(2)) + 1e-10


def test_grid_is_production_v1():
    assert len(GRID) == 3500 and GRID[0] == 10.0 and abs(GRID[-1] - 79.98) < 1e-9


@pytest.mark.parametrize("mu", [10.5, 14.99, 15.0, 22.37, 30.0, 30.01, 37.64, 55.5, 79.97])
def test_combined_peak_equals_pysimxrd(mu):
    funs = pytest.importorskip("Pysimxrd.utils.funs")
    g, s = _widths(mu)
    with np.errstate(all="ignore"):
        a = funs.combined_peak(GRID, 3.0, mu, g, s, 50, 5, 2.5, 0.02)
    b = combined_peak_fast(GRID, 3.0, mu, g, s, 50, 5, 2.5, 0.02)
    assert np.isfinite(b).all()
    if np.isnan(a).any():  # pysimxrd's 0/0 case (a local grid point exactly at mu): documented deviation
        pytest.skip("pysimxrd returns NaN for this mu; ours is finite by design")
    assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(a))


def test_strain_scales_vectors_keeps_angles():
    L = np.array([[3.0, 0, 0], [1.0, 4.0, 0], [0.5, 0.2, 5.0]])
    L1 = strain_lattice(L, (0.01, -0.002, 0.0))
    n0, n1 = np.linalg.norm(L, axis=1), np.linalg.norm(L1, axis=1)
    assert np.allclose(n1 / n0 - 1, [0.01, -0.002, 0.0])
    cos = lambda M, i, j: M[i] @ M[j] / np.linalg.norm(M[i]) / np.linalg.norm(M[j])  # noqa: E731
    assert all(np.isclose(cos(L, i, j), cos(L1, i, j)) for i, j in ((0, 1), (0, 2), (1, 2)))


def test_patterns_scaled_and_shift_with_strain():
    mu, inten = np.array([30.0, 45.0]), np.array([100.0, 50.0])
    p = perturbed_pattern(mu, inten, PysimxrdParams(), np.random.default_rng(0))
    assert p.max() == pytest.approx(100.0) and p.min() >= 0 and np.isfinite(p).all()
    # a 0.5 % larger d-spacing moves the 45° peak to lower angle
    mu2 = 2 * np.degrees(np.arcsin(np.sin(np.radians(mu / 2)) / 1.005))
    q = perturbed_pattern(mu2, inten, PysimxrdParams(), np.random.default_rng(0))
    w = (GRID > 40) & (GRID < 50)
    assert GRID[w][np.argmax(q[w])] < GRID[w][np.argmax(p[w])]
    i = ideal_pattern(mu, inten)
    assert i.max() == 100.0 and np.count_nonzero(i) == 2


def test_validator_rejects_lfs_pointer_and_truncation(tmp_path):
    from simxrd_ml.data.validation import array_file_problem

    ptr = tmp_path / "ptr.npy"
    ptr.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 840000128\n")
    assert "LFS" in array_file_problem(ptr)
    good = tmp_path / "good.npy"
    np.save(good, np.zeros((10, 3500)))
    assert array_file_problem(good) is None
    trunc = tmp_path / "trunc.npy"
    trunc.write_bytes(good.read_bytes()[:5000])
    assert array_file_problem(trunc) is not None

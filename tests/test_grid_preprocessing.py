import numpy as np
import pytest
import torch

from simxrd_ml.preprocessing.grid import (
    PRETRAINED_GRID,
    PRODUCTION_V1_GRID,
    AngularGrid,
    convert_wavelength,
    coverage_mask,
    q_to_two_theta,
    resample_pattern,
    two_theta_to_q,
    validate_coordinates,
)
from simxrd_ml.preprocessing.pipeline import ZSCORE_EPS, PreprocessConfig, XRDPreprocessor, preprocess_numpy


def test_grids():
    assert PRETRAINED_GRID.n == 8500 and PRETRAINED_GRID.start == 5.0 and PRETRAINED_GRID.step == 0.01
    assert np.isclose(PRETRAINED_GRID.values[-1], 89.99)
    assert PRODUCTION_V1_GRID.n == 3500 and np.isclose(PRODUCTION_V1_GRID.values[-1], 79.98)
    g = AngularGrid.from_values(np.arange(10, 80, 0.02))
    assert g.n == 3500 and np.isclose(g.step, 0.02)


def test_validate_coordinates_rejects_bad():
    with pytest.raises(ValueError):
        validate_coordinates(np.array([1.0, 1.0, 2.0]))
    with pytest.raises(ValueError):
        validate_coordinates(np.array([1.0, np.nan, 2.0]))


def test_linear_resample_exact_and_coverage():
    src = PRODUCTION_V1_GRID.values
    y = 3.0 * src + 1.0
    out, mask = resample_pattern(y, src, PRETRAINED_GRID.values, fill_value=-7.0)
    assert np.allclose(out[mask], 3.0 * PRETRAINED_GRID.values[mask] + 1.0)
    assert np.all(out[~mask] == -7.0)
    # 5.00-9.99 (500 bins) and 79.99-89.99 (1001 bins) are unobserved
    assert (~mask).sum() == 1501
    assert coverage_mask(src, np.array([9.999, 10.0, 79.98, 79.99])).tolist() == [False, True, True, False]


def test_nonfinite_policy():
    src = PRODUCTION_V1_GRID.values
    y = np.ones(src.size)
    y[5] = np.nan
    with pytest.raises(ValueError):
        resample_pattern(y, src, src)
    out, _ = resample_pattern(y, src, src, nonfinite="zero")
    assert out[5] == 0.0


def test_pchip_no_negative():
    src = np.linspace(10, 20, 101)
    y = np.zeros(101)
    y[50] = 100.0
    out, _ = resample_pattern(y, src, np.linspace(10, 20, 1001), method="pchip")
    assert out.min() >= -1e-12


def test_wavelength_roundtrip():
    tt = np.linspace(10, 80, 50)
    q = two_theta_to_q(tt, 1.54184)
    assert np.allclose(q_to_two_theta(q, 1.54184), tt)
    x2, _ = convert_wavelength(tt, np.ones_like(tt), 1.54184, 1.5406)
    # d-spacing preserved
    d0 = 1.54184 / (2 * np.sin(np.deg2rad(tt) / 2))
    d1 = 1.5406 / (2 * np.sin(np.deg2rad(x2) / 2))
    assert np.allclose(d0, d1)


@pytest.mark.parametrize("fill_space", ["raw", "normalized"])
def test_torch_matches_numpy(fill_space, rng):
    cfg = PreprocessConfig(PRODUCTION_V1_GRID, PRETRAINED_GRID, zscore_mean=0.02, zscore_std=0.07, fill_space=fill_space)
    y = rng.random((3, 3500)) * 100
    ref, mask, zf = preprocess_numpy(y, cfg)
    out, m = XRDPreprocessor(cfg)(torch.from_numpy(y))
    out = out.reshape(ref.shape)  # torch output carries the upstream channel dim (B, 1, n)
    assert np.allclose(out.double().numpy(), ref, atol=1e-5)
    assert np.array_equal(m.reshape(-1, mask.size)[0].numpy(), mask)
    # max-normalization + z-score with the upstream epsilon
    if fill_space == "raw":
        assert np.isclose(ref[:, mask].max(), (1 - 0.02) / (0.07 + ZSCORE_EPS))


def test_zero_pattern_flag():
    cfg = PreprocessConfig(PRODUCTION_V1_GRID, PRETRAINED_GRID)
    out, _, zf = preprocess_numpy(np.zeros(3500), cfg)
    assert zf and np.all(out == 0)

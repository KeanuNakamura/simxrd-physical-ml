"""Six-parameter cell refinement on patterns rendered by the same forward model (no dataset needed)."""

import numpy as np
import torch

from simxrd_ml.physics.refine import cell_metric, refine_cem, render
from simxrd_ml.physics.reflections import ReferenceCrystal, cell_params, deform_metric


def _setup():
    G0 = deform_metric(np.diag([16.0, 30.25, 42.25]), np.zeros(3), np.array([4.0, 11.0, -3.0]))  # triclinic
    hkl = np.array([[h, k, m] for h in range(-2, 3) for k in range(-2, 3) for m in range(0, 3)
                    if (h, k, m) != (0, 0, 0)], dtype=float)
    rng = np.random.default_rng(0)
    w = rng.uniform(0.2, 1.0, len(hkl))
    c = ReferenceCrystal(0, G0, np.eye(3)[None], np.zeros(len(hkl)), w, hkl, np.arange(len(hkl)), w)
    off = torch.arange(-20, 21, dtype=torch.float32)
    kernels = torch.exp(-0.5 * (off / 4.0) ** 2)[None]
    return c, kernels / kernels.sum()


def test_cell_metric_matches_reference_geometry_and_rejects_impossible_cells():
    c, _ = _setup()
    x = torch.tensor([[0.01, -0.02, 0.03, 0.004, -0.006, 0.002], [0, 0, 0, 1.2, 1.2, 1.2]], dtype=torch.float64)
    G, valid = cell_metric(c.G0, x, torch.device("cpu"))
    p0, p1 = cell_params(c.G0), cell_params(G[0].numpy())
    assert np.allclose(p1 / p0 - 1, x[0].numpy(), atol=1e-9)
    assert valid.tolist() == [True, False]


def test_cem_recovers_six_ratios_and_holds_known_ones_fixed():
    c, kernels = _setup()
    dev = torch.device("cpu")
    hkl, w = torch.tensor(c.hkl), torch.tensor(c.weight)
    truth = np.array([0.004, -0.003, 0.002, 0.0015, -0.001, 0.002])
    y = render(hkl, w, c.G0, torch.tensor(truth[None]), kernels, 10**6, dev)[0]
    start = truth + np.array([8e-4, -6e-4, 7e-4, -1.5e-3, 1e-3, -2e-3])
    x, sc = refine_cem(y, c, kernels, 10**6, dev, start, np.full(6, 1.5e-3), iters=14, pop=256, elite=20)
    assert sc > 0.999 and np.abs(x - truth).max() < 1e-4
    # known angles: held exactly, and the axes are still recovered
    start2 = np.concatenate([start[:3], truth[3:]])
    x2, _ = refine_cem(y, c, kernels, 10**6, dev, start2, np.array([1.5e-3] * 3 + [0.0] * 3), iters=12, pop=128, elite=12)
    assert np.array_equal(x2[3:], truth[3:]) and np.abs(x2[:3] - truth[:3]).max() < 5e-5

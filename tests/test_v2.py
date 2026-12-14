"""Production DB v2: loader safeguards, GPU/CPU forward model, proposer building blocks, refinement."""

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from simxrd_ml.data.paired import PairedSplit
from simxrd_ml.data.production_v2 import ProductionV2Data, make_stratified_split
from simxrd_ml.data.schema import resolve_targets
from simxrd_ml.models import v2_proposer as vp
from simxrd_ml.physics import refine_v2 as rv
from simxrd_ml.physics.reflections import laue_rotations_of_cell
from simxrd_ml.simulation import v2_torch as vt
from simxrd_ml.simulation.v2_crystal import crystal_factors

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROCKSALT = (np.eye(3) * 5.64,
            np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0], [.5, 0, 0], [0, .5, 0], [0, 0, .5], [.5, .5, .5]]),
            np.array([11] * 4 + [17] * 4))
TRICLINIC = (np.array([[4.1, 0, 0], [0.5, 5.2, 0], [-0.4, 0.7, 6.3]]),
             np.array([[0, 0, 0], [0.31, 0.42, 0.57], [0.63, 0.18, 0.27]]), np.array([22, 8, 14]))


@pytest.fixture(scope="module")
def sim():
    pytest.importorskip("pymatgen")  # the [sim] extra
    return vt.V2Simulator(vt.CrystalBank([crystal_factors(*c) for c in (ROCKSALT, TRICLINIC)], DEV), 24)


def _package(root, n_struct=2, n_var=3, bins=3501):
    (root / "arrays").mkdir(parents=True)
    (root / "metadata").mkdir()
    n = n_struct * n_var
    np.save(root / "arrays" / "ideal_xrd.npy", np.ones((n_struct, bins), np.float32))
    np.save(root / "arrays" / "perturbed_xrd.npy", np.ones((n, bins), np.float32))
    np.save(root / "arrays" / "two_theta.npy", 10 + 0.02 * np.arange(bins))
    sid = np.arange(n_struct) + 100
    pd.DataFrame({"structure_id": sid, "structure_index": sid, "local_structure_index": np.arange(n_struct),
                  "duplicate_group_id": 0, "split_guard_group_id": sid}).to_csv(root / "metadata" / "structures.csv", index=False)
    s = np.repeat(np.arange(n_struct), n_var)
    d = {"structure_id": sid[s], "structure_index": sid[s], "local_structure_index": s, "xrd_row": np.arange(n) + 50,
         "local_sample_index": np.arange(n)}
    d.update({f"strain_{a}": 0.01 for a in "abc"})
    d.update({f"{a}_ratio": 1.002 for a in ("alpha", "beta", "gamma")})
    pd.DataFrame(d).to_csv(root / "metadata" / "samples.csv", index=False)
    return sid


def test_loader_requires_and_checks_the_split(tmp_path):
    sid = _package(tmp_path / "p")
    with pytest.raises(ValueError, match="unsplit"):
        ProductionV2Data(tmp_path / "p", None)
    f = tmp_path / "split.csv"
    pd.DataFrame({"structure_id": sid, "split": ["train", "val"]}).to_csv(f, index=False)
    with pytest.raises(ValueError, match="duplicate_group_id"):  # both structures share one duplicate group
        ProductionV2Data(tmp_path / "p", f)
    pd.DataFrame({"structure_id": sid[:1], "split": ["train"]}).to_csv(f, index=False)
    with pytest.raises(ValueError, match="exactly once"):
        ProductionV2Data(tmp_path / "p", f)


def test_loader_hides_the_zero_shift_fill(tmp_path):
    sid = _package(tmp_path / "p")
    f = tmp_path / "split.csv"
    pd.DataFrame({"structure_id": sid, "split": ["train", "train"]}).to_csv(f, index=False)
    d = ProductionV2Data(tmp_path / "p", f)
    sp = PairedSplit(d, "train", resolve_targets(["strain_rms"]))
    y = sp[[0, 3]]["perturbed"]
    assert (y[:, :5] == 0).all() and (y[:, -5:] == 0).all() and (y[:, 5:-5] == 1).all()
    sp.reference_rows = np.zeros(len(sp), int)  # a measured pattern used as the reference is masked as well
    assert (sp[[0]]["ideal"][:, :5] == 0).all()
    assert np.allclose(d.samples["dratio_alpha"], 0.002) and np.allclose(d.samples["strain_rms"], 0.01)


def test_stratified_split_is_structure_disjoint_and_reproducible():
    st = pd.DataFrame({"structure_id": np.arange(60), "mp_id": [f"mp-{i}" for i in range(60)], "crystal_system": np.repeat(["cubic", "triclinic", "hexagonal"], 20)})
    a, b = (make_stratified_split(st, 12, 12, 1, {5: "train", 7: "test"}).set_index("structure_id")["split"] for _ in range(2))
    assert list(a) == list(b) and (a == "val").sum() == 12 and (a == "test").sum() == 12
    assert a[5] == "train" and a[7] == "test"


def test_peak_positions_follow_bragg(sim):
    idx = torch.tensor([0], device=DEV)
    _, tt, inten, _ = sim.peaks(idx, sim.bank.lattice[idx], torch.zeros(1, device=DEV))
    top = float(tt[inten.argmax()])
    assert abs(top - 2 * math.degrees(math.asin(1.54184 / (2 * 5.64 / 2)))) < 1e-3  # rock salt: (200)


def test_lattice_round_trip(sim):
    idx = torch.tensor([0, 1], device=DEV)
    L0 = sim.bank.lattice[idx]
    d = vt.V2Sampler(sim, 0).draw(idx)
    th = rv.ratios_to_theta(L0, d["ratio"])
    assert torch.allclose(rv.theta_to_ratios(L0, th), d["ratio"], atol=1e-12)
    assert torch.allclose(rv.deformed_metric(L0, th), d["lattice"] @ d["lattice"].transpose(1, 2), atol=1e-9)


def test_lsq_jacobian_matches_finite_differences(sim):
    L0 = sim.bank.lattice[[1]]
    hkl = torch.tensor([[[1.0, 0, 0], [0, 1, 2], [1, -1, 1], [2, 1, 0]]], dtype=torch.float64, device=DEV)
    x0 = torch.tensor([[0.01, -0.02, 0.015, 0.002, -0.001, 0.003, 0.0]], dtype=torch.float64, device=DEV)

    def dsp(x):
        return 1 / torch.sqrt(torch.einsum("bki,bij,bkj->bk", hkl, torch.linalg.inv(rv.deformed_metric(L0, x)), hkl))

    G = rv.deformed_metric(L0, x0)
    J = vp.lsq_jacobian(hkl, G, torch.linalg.inv(G), torch.ones(1, 4, dtype=torch.float64, device=DEV))
    for j in range(6):
        h = torch.zeros_like(x0)
        h[0, j] = 1e-6
        fd = (dsp(x0 + h) - dsp(x0 - h)) / 2e-6 / dsp(x0)
        assert torch.allclose(J[..., j], fd, atol=1e-6)


def test_orbit_targets_contain_the_label_and_respect_symmetry(sim):
    idx = torch.tensor([0], device=DEV)
    R = torch.tensor(laue_rotations_of_cell(*ROCKSALT), device=DEV)[None]
    L0 = sim.bank.lattice[idx]
    d = vt.V2Sampler(sim, 1).draw(idx)
    im, ok = vp.orbit_targets(L0, d["lattice"], R, torch.tensor([24], device=DEV))
    lab = rv.ratios_to_theta(L0, d["ratio"])
    assert ok.all() and im.shape == (1, 24, 6)
    assert float((im[0] - lab).abs().amax(1).min()) < 1e-9
    swapped = lab[:, [1, 0, 2, 4, 3, 5]]  # a <-> b (and alpha <-> beta) describes the same powder pattern
    assert float((im[0, :, :3] - swapped[:, :3]).abs().amax(1).min()) < 1e-9


def test_fill_holes_repairs_single_bins_only():
    x = torch.arange(3501, device=DEV, dtype=torch.float32)
    y = 50 * torch.exp(-0.5 * ((x - 1500) / 12) ** 2)[None] + 5 + 0.05 * torch.randn(1, 3501, device=DEV)
    z = y.clone()
    z[0, 1500] = 5.0
    assert abs(float(vt.fill_holes(z)[0, 1500] - y[0, 1500])) < 1.0
    assert torch.equal(vt.fill_holes(y), y)


def test_proposer_starts_at_the_prior_and_accepts_known_parameters(sim):
    torch.manual_seed(0)
    idx = torch.tensor([0, 1], device=DEV)
    s = vt.V2Sampler(sim, 2)
    y = vp.preprocess(s.patterns(s.draw(idx)))
    m = vp.CellProposer(max_tokens=24, width=32, heads=4, stages=((0.065, 33, 1), (0.02, 33, 1))).to(DEV).eval()
    with torch.no_grad():
        o = m(y, idx, sim)
        assert len(o) == 2 and float(o[0]["x"].abs().max()) < 1e-9  # zero-initialised heads: prior mean
        mean, sd = torch.zeros(2, 7, dtype=torch.float64, device=DEV), m.sd.repeat(2, 1).clone()
        mean[:, 6], sd[:, 6] = 0.06, 1e-6
        o = m(y, idx, sim, prior_mean=mean, prior_sd=sd)
    assert torch.allclose(o[-1]["x"][:, 6], mean[:, 6], atol=1e-5)
    assert float(torch.diagonal(o[-1]["cov"], dim1=1, dim2=2)[:, 6].max()) < 1e-11


@pytest.mark.slow
def test_refiner_recovers_the_cell_of_a_simulated_pattern(sim):
    idx = torch.tensor([1], device=DEV)
    s = vt.V2Sampler(sim, 3)
    d = s.draw(idx)
    y = s.patterns(d, holes=False)
    t = rv.ratios_to_theta(sim.bank.lattice[idx], d["ratio"]).float()
    r = rv.V2Refiner(sim)
    th0 = r.mean.repeat(1, 1)
    th0[:, :6] = t
    th0[:, :3] += 0.002
    f = r.fit(y, idx, th0, iters=12)
    assert float(f.chi2) < 2.0
    sd = torch.diagonal(f.cov, dim1=1, dim2=2).sqrt()[:, :3]
    assert float((f.theta[:, :3] - t[:, :3]).abs().max()) < max(1e-3, 5 * float(sd.max()))


def test_split_file_of_the_subset_is_grouped():
    from pathlib import Path

    f = Path(__file__).resolve().parents[1] / "configs" / "data" / "production_v2_subset_split.csv"
    sp = pd.read_csv(f)
    assert sp["structure_id"].is_unique and json.loads(sp["split"].value_counts().to_json()) == {"train": 160, "val": 48, "test": 48}


def test_nearest_image_uses_the_strain_not_the_angles(sim):
    """A fit with two lengths swapped is the same deformation of a cubic crystal, even if its angles are slightly off."""
    idx = torch.tensor([0], device=DEV)
    L0 = sim.bank.lattice[idx]
    R = torch.tensor(laue_rotations_of_cell(*ROCKSALT), device=DEV)[None]
    t = torch.tensor([[-0.0256, 0.0141, 0.0194, -0.0017, 0.0009, -0.0015]], dtype=torch.float64, device=DEV)
    G = rv.deformed_metric(L0, t)
    im, ok = vp.orbit_targets(L0, torch.linalg.cholesky(G), R, torch.tensor([24], device=DEV))
    fit = torch.tensor([[-0.0259, 0.0191, 0.0138, -0.0014, -0.0012, -0.0017]], dtype=torch.float64, device=DEV)
    n = vp.nearest_image(fit, im, ok, L0)
    assert float((n[:, :3] - fit[:, :3]).abs().max()) < 6e-4
    assert float(vp.strain_distance(L0, G, G)) == 0


def test_alternative_axes_and_solution_probabilities():
    pytest.importorskip("spglib")  # the [sim] extra
    from simxrd_ml.physics import cell_modes as cm

    L0 = np.diag([4.0, 4.0, 6.0]) + np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0.0]])
    exact = laue_rotations_of_cell(L0, np.array([[0, 0, 0], [0.5, 0.5, 0.5]]), np.array([22, 8]))
    assert len(cm.alternative_axes(L0, exact)) == 1  # 4/mmm: exchanging a and b is an exact symmetry
    mono = exact[[np.allclose(r, np.eye(3)) or np.allclose(r, np.diag([1, -1, -1])) for r in exact]]
    alt = cm.alternative_axes(L0, mono)  # same metric, but the crystal only has one 2-fold axis
    assert len(alt) == 4
    t = np.array([0.01, -0.02, 0.015, 0.002, -0.001, 0.003])
    back = cm.reindex(L0, cm.reindex(L0, t, alt[1]), np.linalg.inv(alt[1]))
    assert np.allclose(back, t, atol=1e-12)
    assert np.allclose(cm.cell_vector(cm.metric_of(L0, t)) - cm.cell_vector(L0 @ L0.T), t)
    swapped = cm.reindex(L0, t, next(R for R in alt if abs(R[0, 1]) == 1))
    th = np.stack([t, t + 1e-5, swapped])
    cov = np.repeat(np.eye(6)[None] * 1e-8, 3, 0)
    k, p = cm.modes(L0, mono, th, cov, np.array([10.0, 10.5, 11.0]))
    assert k.tolist() == [0, 2] and np.allclose(p, [1 / (1 + np.exp(-1)), 1 - 1 / (1 + np.exp(-1))])
    k, p = cm.modes(L0, exact, th, cov, np.array([10.0, 10.5, 11.0]))
    assert k.tolist() == [0] and p[0] == 1  # exact symmetry: one solution

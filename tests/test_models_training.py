"""Model zoo forward/backward, freezing, local attention neighbourhoods, cache equivalence, resume, test gating."""

import json

import numpy as np
import pytest
import torch

from simxrd_ml.data.paired import PairedSplit, PairedXRDData
from simxrd_ml.data.schema import resolve_targets
from simxrd_ml.models.paired_transformer import banded_cross_attention
from simxrd_ml.models.registry import ALIASES, build_model

pytestmark = pytest.mark.upstream
BACKBONE = {"variant": "mpfull_aug_bispec", "init": "random", "grid_adapter": {"method": "G-B"},
            "trainability": {"preset": "frozen"}}


@pytest.fixture(scope="module")
def batch(fixture_dataset):
    d = PairedXRDData(fixture_dataset)
    ds = PairedSplit(d, "train", resolve_targets(["strain_rms"]))
    return d, ds, ds[[0, 1, 2, 3]]


@pytest.mark.parametrize("name", ["A", "B", "C", "D1", "D2", "D3", "E", "G", "paired_cnn"])
def test_forward_backward(batch, name):
    d, ds, b = batch
    cfg = {"name": name, "backbone": dict(BACKBONE)}
    m = build_model(cfg, ds.targets, d.grid)
    out = m(b)
    assert out["pred"].shape == (4, 1) and torch.isfinite(out["pred"]).all()
    assert (out["pred"] >= 0).all()  # strain_rms is nonnegative by construction
    out["pred"].sum().backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad]
    assert grads and any(g is not None and g.abs().sum() > 0 for g in grads)
    if hasattr(m, "backbone") and name != "B":
        assert all(p.grad is None for p in m.backbone.encoder.parameters())  # frozen encoder gets no gradient


@pytest.mark.parametrize("name", ["G", "paired_cnn", "D1"])
def test_predict_frame_physical_units(batch, name):
    from simxrd_ml.training.trainer import predict

    d, ds, _ = batch
    m = build_model({"name": name, "backbone": dict(BACKBONE)}, ds.targets, d.grid)
    df = predict(m, ds, torch.device("cpu"), 16)
    assert len(df) == len(ds) and {"strain_rms_true", "strain_rms_pred", "structure_index"} <= set(df.columns)
    assert np.allclose(df["strain_rms_true"].to_numpy(), ds.target_values[:, 0])  # physical units


def test_physics_hybrid(batch):
    d, ds, b = batch
    m = build_model({"name": "F", "backbone": dict(BACKBONE)}, ds.targets, d.grid)
    from simxrd_ml.physics.alignment import FEATURE_NAMES

    m.set_feature_stats(torch.zeros(len(FEATURE_NAMES)), torch.ones(len(FEATURE_NAMES)))
    b = dict(b, phys=torch.randn(4, len(FEATURE_NAMES)))
    assert m(b)["pred"].shape == (4, 1)


def test_probabilistic_head(batch):
    d, ds, b = batch
    m = build_model({"name": "A", "probabilistic": True, "backbone": dict(BACKBONE)}, ds.targets, d.grid)
    out = m(b)
    assert (out["var"] > 0).all()


@pytest.mark.parametrize("preset,expect_trainable", [("frozen", False), ("last2", True), ("full", True)])
def test_trainability_presets(batch, preset, expect_trainable):
    d, ds, _ = batch
    bbcfg = dict(BACKBONE, trainability={"preset": preset})
    m = build_model({"name": "A", "backbone": bbcfg}, ds.targets, d.grid)
    enc = m.backbone.encoder
    trainable = {n for n, p in enc.model.named_parameters() if p.requires_grad}
    assert bool(trainable) == expect_trainable
    # inactive modules of the dense path are never trainable; the fixed PE table never is
    assert not any(n.startswith(("lin_xrd", "cross_attn_blocks", "comp_embedding")) for n in trainable)
    assert "tokenizer.pos_encoding" not in trainable
    if preset == "last2":
        assert all(n.startswith(("self_attn_blocks.10", "self_attn_blocks.11")) or "pool" in n or "output_token" in n
                   or n.startswith("ln.") for n in trainable)
    if preset == "frozen":
        assert not enc.model.training


def test_banded_attention_neighbourhood():
    torch.manual_seed(0)
    B, T, C, r = 1, 12, 8, 2
    q = torch.randn(B, T, C)
    k = torch.randn(B, T, C, requires_grad=True)
    v = torch.randn(B, T, C, requires_grad=True)
    att, off, w = banded_cross_attention(q, k, v, r, n_heads=2)
    i = 6
    att[0, i].sum().backward()
    touched = (v.grad[0].abs().sum(-1) > 0).nonzero().flatten().tolist()
    assert touched == list(range(i - r, i + r + 1))
    assert w.shape == (B, T, 2, 2 * r + 1) and torch.allclose(w.sum(-1), torch.ones(B, T, 2))
    # edges: no attention to padded positions
    assert torch.allclose(w[0, 0, :, :r], torch.zeros(2, r))


@pytest.mark.parametrize("extra", [
    {"name": "H"}, {"name": "H", "attn_layers": 0, "use_ideal_window": False, "max_peaks": 8},
    {"name": "G", "axis": "log_sin", "axis_points": 512, "window_pts": 32, "stride_pts": 16},
    {"name": "G", "inputs": ["pert", "diff"], "pool": "mean", "use_pos": False, "norm": False},
    {"name": "G", "conv_layers": 3, "conv_dilations": [1, 2, 4], "attn_layers": 1, "ideal_blur_deg": 0.1},
])
def test_task_specific_models(batch, extra):
    d, ds, b = batch
    m = build_model(dict(extra), ds.targets, d.grid)
    out = m(b)
    assert out["pred"].shape == (4, 1) and torch.isfinite(out["pred"]).all() and (out["pred"] >= 0).all()
    out["pred"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_peak_token_strain_coordinates(batch):
    """A reflection displaced by an isotropic strain eps must appear at e = eps in H's sampling grid."""
    d, ds, _ = batch
    m = build_model({"name": "H", "max_peaks": 1, "strain_points": 401}, ds.targets, d.grid)
    tt = torch.as_tensor(d.grid.values, dtype=torch.float32)
    k0, eps = d.grid.n // 2, 0.005
    th0 = torch.deg2rad(tt[k0] / 2)
    tt_shift = 2 * torch.rad2deg(torch.asin(torch.sin(th0) / (1 + eps)))  # d -> d (1 + eps)
    pert = torch.exp(-0.5 * ((tt - tt_shift) / (2 * d.grid.step)) ** 2).unsqueeze(0)
    idx = torch.tensor([[k0]])
    theta = torch.deg2rad((m.start + m.step * idx.float()) / 2)
    pos = idx.float().unsqueeze(-1) + (-2.0 * torch.rad2deg(torch.tan(theta)) / m.step).unsqueeze(-1) * m.e_grid
    e_hat = float(m.e_grid[m._sample(pert, pos)[0, 0].argmax()])
    assert abs(e_hat - eps) < 3e-4


def test_cv_folds_are_structure_level_and_exclude_test(fixture_dataset):
    from simxrd_ml.data.paired import cv_fold_structures
    d = PairedXRDData(fixture_dataset)
    test_ids = set(d.split_structures("test").tolist())
    pool = set(d.split_structures("train").tolist()) | set(d.split_structures("val").tolist())
    seen = []
    for k in range(3):
        tr, va = cv_fold_structures(d, 3, k, seed=1)
        assert not set(tr) & set(va) and set(tr) | set(va) == pool and not (set(tr) | set(va)) & test_ids
        seen += va
        t = resolve_targets(["strain_rms"])
        s_tr = PairedSplit(d, "train", t, tr, source_splits=("train", "val"))
        s_va = PairedSplit(d, "val", t, va, source_splits=("train", "val"))
        assert not set(s_tr.structure_index.tolist()) & set(s_va.structure_index.tolist())
        assert not set(s_va.structure_index.tolist()) & test_ids
    assert sorted(seen) == sorted(pool)
    with pytest.raises(ValueError):
        PairedSplit(d, "val", resolve_targets(["strain_rms"]), None, source_splits=("test",))


def test_aliases_cover_required():
    assert {"A", "B", "C", "D1", "D2", "D3", "E", "F", "G", "H"} <= set(ALIASES)


def _cfg(root, out, name, cache, epochs=2, **extra):
    return {"data": {"root": str(root), "targets": ["strain_rms"]},
            "model": {"name": "A", "backbone": dict(BACKBONE)},
            "run": {"name": name, "output_dir": str(out), "device": "cpu", "seed": 0, "n_boot": 0, **extra},
            "training": {"epochs": epochs, "batch_size": 8, "loss": "mse", "warmup_ratio": 0.0,
                         "early_stopping": {"patience": 10},
                         "feature_cache": {"enabled": cache, "dir": str(out / "cache")}}}


@pytest.mark.slow
def test_cache_equivalence_resume_and_gating(fixture_dataset, tmp_path):
    from simxrd_ml.training.trainer import run_training

    r_nc = run_training(_cfg(fixture_dataset, tmp_path, "nocache", False))
    r_c = run_training(_cfg(fixture_dataset, tmp_path, "cache", True))
    h_nc = json.load(open(r_nc / "results.json"))
    h_c = json.load(open(r_c / "results.json"))
    assert np.isclose(h_nc["val"]["strain_rms"]["overall"]["mae"], h_c["val"]["strain_rms"]["overall"]["mae"], rtol=1e-3)
    # test split untouched unless explicitly requested
    assert not (r_c / "predictions_test.csv").exists() and h_c["test_evaluated"] is False
    # resume: interrupt after 1 of 2 epochs (same schedule), resume -> identical to 2 epochs straight
    r_int = run_training(_cfg(fixture_dataset, tmp_path, "resume", True, epochs=2, stop_after_epochs=1))
    assert not (r_int / "results.json").exists() and (r_int / "checkpoint_last.pt").exists()
    r_res = run_training(_cfg(fixture_dataset, tmp_path, "resume", True, epochs=2), resume=True)
    a = json.load(open(r_res / "results.json"))["val"]["strain_rms"]["overall"]["mae"]
    assert np.isclose(a, h_c["val"]["strain_rms"]["overall"]["mae"], rtol=1e-5)
    # explicit test gating
    r_t = run_training(_cfg(fixture_dataset, tmp_path, "withtest", True, epochs=1, evaluate_test=True))
    assert (r_t / "predictions_test.csv").exists()


def test_feature_cache_refuses_trainable(fixture_dataset, tmp_path):
    from simxrd_ml.models.backbone_factory import build_backbone
    from simxrd_ml.training.feature_cache import FeatureCache, IncompatibleCacheError

    d = PairedXRDData(fixture_dataset)
    bb = build_backbone(dict(BACKBONE, trainability={"preset": "last2"}), d.grid)
    with pytest.raises(IncompatibleCacheError):
        FeatureCache(tmp_path, bb, d, ("pooled",))
    bb2 = build_backbone(BACKBONE, d.grid)
    k1 = FeatureCache(tmp_path, bb2, d, ("pooled",)).key_hash
    k2 = FeatureCache(tmp_path, bb2, d, ("block12",)).key_hash
    bb3 = build_backbone(dict(BACKBONE, grid_adapter={"method": "G-A"}), d.grid)
    k3 = FeatureCache(tmp_path, bb3, d, ("pooled",)).key_hash
    assert len({k1, k2, k3}) == 3


def test_collaborator_checkpoint_strict_and_hash(tmp_path):
    from simxrd_ml.models.baselines_nn import CollaboratorCNN
    from simxrd_ml.preprocessing.grid import PRODUCTION_V1_GRID
    from simxrd_ml.utils.io import sha256_file

    targets = resolve_targets(["strain_rms"])
    ref = CollaboratorCNN({"kind": "C"}, targets, PRODUCTION_V1_GRID)
    ck = tmp_path / "best_model.pt"
    torch.save({"model_state_dict": ref.net.state_dict(), "target_scale": 100.0, "epoch": 9}, ck)
    digest = sha256_file(ck)
    m = CollaboratorCNN({"kind": "C", "checkpoint": str(ck), "checkpoint_sha256": digest}, targets, PRODUCTION_V1_GRID)
    assert m.checkpoint_meta["sha256_verified"] and m.checkpoint_meta["epoch"] == 9
    for k, v in m.net.state_dict().items():
        assert torch.equal(v, ref.net.state_dict()[k])
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        CollaboratorCNN({"kind": "C", "checkpoint": str(ck), "checkpoint_sha256": "0" * 64}, targets, PRODUCTION_V1_GRID)
    bad = tmp_path / "bad.pt"
    sd = dict(ref.net.state_dict())
    sd.pop(next(iter(sd)))
    torch.save({"model_state_dict": sd, "target_scale": 100.0}, bad)
    with pytest.raises(RuntimeError, match="Missing key"):
        CollaboratorCNN({"kind": "C", "checkpoint": str(bad)}, targets, PRODUCTION_V1_GRID)


MODEL_C_SHA256 = "fd189655f72db4657f8d9a90c59af9be08c4bf7e4c13ac9d007916e72fcdeea2"


def _model_c_checkpoint():
    import os
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cands = [os.environ.get("SIMXRD_MODEL_C_CHECKPOINT"),
             root / "model_cnn/model_baseline/runs/model_c_production_v1/best_model.pt",
             root / "references/model_c/model_baseline/runs/model_c_production_v1/best_model.pt"]
    return next((Path(c) for c in cands if c and Path(c).is_file()), None)


def test_collaborator_model_c_checkpoint():
    """The real Model C checkpoint (when present) matches the pinned hash and loads strictly."""
    import yaml

    from simxrd_ml.models.baselines_nn import CollaboratorCNN
    from simxrd_ml.preprocessing.grid import PRODUCTION_V1_GRID

    ck = _model_c_checkpoint()
    if ck is None:
        pytest.skip("Model C checkpoint not present (set SIMXRD_MODEL_C_CHECKPOINT)")
    from pathlib import Path

    cfg_path = Path(__file__).resolve().parents[1] / "configs/experiments/collab_model_c_eval.yaml"
    assert yaml.safe_load(cfg_path.read_text())["model"]["checkpoint_sha256"] == MODEL_C_SHA256
    m = CollaboratorCNN({"kind": "C", "checkpoint": str(ck), "checkpoint_sha256": MODEL_C_SHA256},
                        resolve_targets(["strain_rms"]), PRODUCTION_V1_GRID)
    assert m.checkpoint_meta["epoch"] == 9 and m.checkpoint_meta["sha256_verified"]
    x = torch.rand(2, 3500, dtype=torch.float64)
    out = m.eval()({"ideal": x, "perturbed": x.flip(0)})["pred"]
    assert out.shape == (2, 1) and torch.isfinite(out).all()

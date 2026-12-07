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


def test_aliases_cover_required():
    assert {"A", "B", "C", "D1", "D2", "D3", "E", "F", "G"} <= set(ALIASES)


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

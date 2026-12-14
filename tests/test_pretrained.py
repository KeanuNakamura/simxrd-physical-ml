"""Checks against the real released checkpoint (skipped unless scripts/fetch_pretrained.py has run)."""

import pytest
import torch

from simxrd_ml.backbones.checkpoints import VARIANTS, load_bundle
from simxrd_ml.backbones.encoder import PretrainedXRDEncoder, active_parameter_report

pytestmark = [pytest.mark.pretrained, pytest.mark.upstream]


@pytest.fixture(scope="module")
def enc():
    return PretrainedXRDEncoder.from_bundle(load_bundle("mpfull_aug_bispec"))


def test_bundle_identity():
    b = load_bundle("mpfull_aug_bispec")
    assert b.weights_sha256 == VARIANTS["mpfull_aug_bispec"].best_val_sha256
    assert abs(b.zscore[0] - 0.0204022116959095) < 1e-12


def test_architecture_from_weights(enc):
    s = enc.spec
    assert (s.input_dim, s.window_size, s.stride, s.num_windows) == (8500, 50, 25, 339)
    assert (s.d_model, s.h_dim, s.n_head, s.n_self_layer) == (256, 512, 8, 12)
    assert len(s.allowed_indices) == 180


def test_bit_exact_upstream_forward(enc):
    """Algorithmic identity is checked bit-exactly in float64. In float32 some CPU builds (aarch64/DGX Spark,
    torch 2.14) reassociate reductions depending on tensor layout: there even the unmodified upstream forward
    changes by ~1e-4 between batch sizes 1 and 2, so fp32 is checked to a tolerance of that order."""
    import copy

    torch.manual_seed(0)
    x = torch.randn(2, 1, 8500)
    e64 = copy.deepcopy(enc).double()
    with torch.no_grad():
        assert torch.equal(e64.upstream_forward(x.double()), e64.forward_features(x.double(), ("head",))["head"])
        a, b = enc.upstream_forward(x), enc.forward_features(x, ("head",))["head"]
    assert ((a - b).norm() / a.norm()) < 1e-4


def test_active_parameters(enc):
    r = active_parameter_report(enc)
    assert r["n_total"] == 13804800 and r["n_active"] == 10808832
    assert any(k.startswith("lin_xrd") for k in r["inactive"])
    assert any(k.startswith("comp_embedding") for k in r["inactive"])


def test_strict_loading_rejects_mismatch():
    from simxrd_ml.backbones.encoder import ArchitectureSpec, build_upstream_model

    b = load_bundle("mpfull_aug_bispec")
    sd = dict(b.load_state_dict())
    sd.pop("ln.weight")
    m = build_upstream_model(ArchitectureSpec.from_state_dict(b.load_state_dict(), b.model_config))
    with pytest.raises(RuntimeError):
        m.load_state_dict(sd, strict=True)


@pytest.mark.cuda
def test_cuda_bf16_close(enc):
    from simxrd_ml.models.backbone_factory import build_backbone
    from simxrd_ml.preprocessing.grid import PRODUCTION_V1_GRID

    bb = build_backbone({"grid_adapter": {"method": "G-B"}}, PRODUCTION_V1_GRID).cuda()
    y = torch.rand(8, 3500, device="cuda") * 100
    with torch.no_grad():
        a = bb.encode(y, ("pooled",))["pooled"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            b = bb.encode(y, ("pooled",))["pooled"].float()
    assert (a - b).norm() / a.norm() < 0.05

"""Grid adapter equivalences (random-init encoder: the identities are architectural, not weight-dependent)."""

import numpy as np
import pytest
import torch

from simxrd_ml.backbones.encoder import ArchitectureSpec, PretrainedXRDEncoder
from simxrd_ml.backbones.grid_adapters import (
    GridAdaptedBackbone,
    GridAdapterConfig,
    interpolation_fold_operators,
)
from simxrd_ml.preprocessing.grid import PRETRAINED_GRID, PRODUCTION_V1_GRID
from simxrd_ml.preprocessing.pipeline import PreprocessConfig, preprocess_numpy

pytestmark = pytest.mark.upstream
Z = (0.0204022116959095, 0.07116957008838654)


@pytest.fixture(scope="module")
def enc():
    torch.manual_seed(0)
    return PretrainedXRDEncoder.random(ArchitectureSpec(), seed=0).eval()


def bb(enc, **kw):
    return GridAdaptedBackbone(enc, PRODUCTION_V1_GRID, GridAdapterConfig(**kw), Z).eval()


@pytest.fixture(scope="module")
def y():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(3, 3500, generator=g) ** 8 * 100  # sparse peaky patterns
    return x.double().float()


def test_token_bookkeeping(enc):
    b = bb(enc, method="G-B")
    assert b.num_tokens == 278
    assert np.isclose(float(b.token_angle[0]), 10.245, atol=1e-4)
    assert np.isclose(float(b.token_angle[-1]), 79.495, atol=1e-4)
    assert int(b.token_idx[0]) == 20  # physical positional row, not reset to 0
    assert bb(enc, method="G-A").num_tokens == 339
    assert bb(enc, method="G-D", native_stride="nonoverlap").num_tokens == 139
    naive = bb(enc, method="G-D0")
    assert naive.num_tokens == 139  # 50 samples x 0.02 deg = 1.0 deg windows


def test_GA_equals_upstream_forward(enc, y):
    cfg = PreprocessConfig(PRODUCTION_V1_GRID, PRETRAINED_GRID, zscore_mean=Z[0], zscore_std=Z[1])
    xz, _, _ = preprocess_numpy(y.double().numpy(), cfg)
    with torch.no_grad():
        ref = enc.upstream_forward(torch.from_numpy(xz).float().unsqueeze(1))
        out = bb(enc, method="G-A").encode(y, ("head",))["head"]
    assert (ref - out).abs().max() < 1e-3


def test_GC_min_coverage_1_equals_GB(enc, y):
    with torch.no_grad():
        fb = bb(enc, method="G-B").encode(y, ("pooled", "block12"))
        c = bb(enc, method="G-C", min_coverage=1.0)
        fc = c.encode(y, ("pooled", "block12"))
    valid = c.token_valid
    assert (fb["pooled"] - fc["pooled"]).abs().max() < 1e-4
    assert (fb["block12"] - fc["block12"][:, valid]).abs().max() < 5e-3


def test_GC_masked_tokens_do_not_influence(enc, y):
    c = bb(enc, method="G-C", min_coverage=1.0)
    y2 = y.clone()
    # unobserved region does not exist in the input; instead change the fill value -> masked tokens change only
    c2 = bb(enc, method="G-C", min_coverage=1.0, fill_raw=0.7)
    with torch.no_grad():
        a = c.encode(y, ("pooled",))["pooled"]
        b = c2.encode(y2, ("pooled",))["pooled"]
    assert (a - b).abs().max() < 1e-5


def test_GD_fold_equals_GB(enc, y):
    with torch.no_grad():
        fb = bb(enc, method="G-B").encode(y, ("pooled", "local"))
        fd = bb(enc, method="G-D").encode(y, ("pooled", "local"))
    assert (fb["local"] - fd["local"]).abs().max() < 1e-3
    assert (fb["pooled"] - fd["pooled"]).abs().max() < 1e-4


def test_fold_operator_reproduces_interpolation():
    U, n = interpolation_fold_operators(2, 50)
    assert U.shape[1:] == (50, n) and n == 26
    assert np.allclose(U.sum(-1), 1.0)  # interpolation weights are a partition of unity
    assert (U >= 0).all()


def test_GD_random_init_differs(enc, y):
    with torch.no_grad():
        a = bb(enc, method="G-D").encode(y, ("pooled",))["pooled"]
        b = bb(enc, method="G-D", native_init="random").encode(y, ("pooled",))["pooled"]
    assert (a - b).abs().max() > 1e-3


def test_adapter_trainability(enc):
    b = bb(enc, method="G-D")
    b.set_adapter_trainable(True)
    assert sum(p.numel() for p in b.adapter_parameters()) == 27136
    assert all(p.requires_grad for p in b.adapter_parameters())
    assert not any(p.requires_grad for p in b.encoder.parameters())

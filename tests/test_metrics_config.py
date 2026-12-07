import numpy as np
import pandas as pd
import pytest
import torch

from simxrd_ml.data.schema import resolve_targets
from simxrd_ml.evaluation.metrics import (
    cluster_bootstrap,
    evaluate_predictions,
    gaussian_nll,
    paired_difference_bootstrap,
    regression_metrics,
    uncertainty_metrics,
)
from simxrd_ml.models.heads import OutputHead
from simxrd_ml.utils.config import apply_override, expand_env, load_config


def test_regression_metrics():
    m = regression_metrics(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 4.0]))
    assert np.isclose(m["mae"], 2 / 3) and np.isclose(m["rmse"], np.sqrt(4 / 3))
    assert m["n"] == 3


def _frame(n_struct=10, per=5, noise=0.001, seed=0):
    r = np.random.default_rng(seed)
    s = np.repeat(np.arange(n_struct), per)
    y = r.uniform(0, 0.01, s.size)
    return pd.DataFrame({"xrd_row": np.arange(s.size), "structure_index": s, "strain_rms_true": y,
                         "strain_rms_pred": y + r.normal(0, noise, s.size)})


def test_cluster_bootstrap_reproducible_and_grouped():
    df = _frame()
    a = cluster_bootstrap(df, lambda d: d["strain_rms_pred"].mean(), n_boot=200, seed=3)
    b = cluster_bootstrap(df, lambda d: d["strain_rms_pred"].mean(), n_boot=200, seed=3)
    assert a == b and a["n_groups"] == 10 and a["ci_low"] <= a["estimate"] <= a["ci_high"]


def test_paired_difference_sign():
    good, bad = _frame(noise=0.0001), _frame(noise=0.003)
    r = paired_difference_bootstrap(good, bad, "strain_rms", n_boot=300)
    assert r["ci_high"] < 0


def test_evaluate_predictions_no_boot():
    out = evaluate_predictions(_frame(), "strain_rms", n_boot=0)
    assert "bootstrap" not in out and "by_rms_band_eval" in out


def test_uncertainty_metrics_calibrated():
    r = np.random.default_rng(0)
    mu = np.zeros(20000)
    y = r.normal(0, 2.0, mu.size)
    u = uncertainty_metrics(y, mu, np.full(mu.size, 4.0))
    assert abs(u["coverage"]["0.9"]["empirical"] - 0.9) < 0.01
    assert np.isfinite(gaussian_nll(y, mu, np.full(mu.size, 4.0)))


def test_output_head_constraints():
    t = resolve_targets(["strain_rms", "strain_a"])
    h = OutputHead(8, t, probabilistic=True)
    out = h(torch.randn(64, 8) * 50)
    assert (out["pred"][:, 0] >= 0).all() and (out["var"] > 0).all()
    assert torch.isfinite(out["pred"]).all()


def test_config_composition(tmp_path, monkeypatch):
    (tmp_path / "base.yaml").write_text("a: {b: 1, c: 2}\nroot: ${SIMXRD_TEST_ROOT}\n")
    (tmp_path / "run.yaml").write_text("defaults: [base.yaml]\na: {c: 3}\n")
    monkeypatch.delenv("SIMXRD_TEST_ROOT", raising=False)
    cfg = load_config(tmp_path / "run.yaml", ["a.d=[1, 2]"])
    assert cfg["a"] == {"b": 1, "c": 3, "d": [1, 2]} and cfg["root"] is None
    monkeypatch.setenv("SIMXRD_TEST_ROOT", "/x")
    assert expand_env({"r": "${SIMXRD_TEST_ROOT}/y"}) == {"r": "/x/y"}
    with pytest.raises(ValueError):
        apply_override({}, "novalue")

"""Shared fixtures. Heavy assets are optional: tests needing them are skipped with a clear reason."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from simxrd_ml.backbones.checkpoints import DEFAULT_VARIANT, available_variants
from simxrd_ml.backbones.upstream import upstream_available


def pytest_collection_modifyitems(config, items):
    have_up = upstream_available()
    have_ck = DEFAULT_VARIANT in available_variants() if have_up else False
    try:
        import torch

        have_cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        have_cuda = False
    try:
        import pymatgen  # noqa: F401

        have_sim = True
    except Exception:  # noqa: BLE001
        have_sim = False
    for item in items:
        if "upstream" in item.keywords and not have_up:
            item.add_marker(pytest.mark.skip(reason="pinned upstream source missing (scripts/fetch_pretrained.py --upstream-only)"))
        if "pretrained" in item.keywords and not have_ck:
            item.add_marker(pytest.mark.skip(reason=f"checkpoint {DEFAULT_VARIANT} missing (scripts/fetch_pretrained.py)"))
        if "cuda" in item.keywords and not have_cuda:
            item.add_marker(pytest.mark.skip(reason="no CUDA device"))
        if "sim" in item.keywords and not have_sim:
            item.add_marker(pytest.mark.skip(reason="pymatgen not installed"))


@pytest.fixture(scope="session")
def fixture_dataset(tmp_path_factory) -> Path:
    """Tiny lattice-only paired dataset (9 structures x 6 samples, production-like grid). No pymatgen."""
    from simxrd_ml.data.synthetic import SyntheticConfig, generate

    out = tmp_path_factory.mktemp("fixture_ds")
    cfg = SyntheticConfig(name="fixture_tests", provenance="fixture", lattice_only=True, n_per_structure=6,
                          grids={"g": {"start": 10.0, "step": 0.02, "n": 3500}}, dtype="float32", seed=123,
                          split_fractions=(0.5, 0.25, 0.25))
    dirs = generate(cfg, out)
    return dirs["g"]


@pytest.fixture()
def merged_parent(fixture_dataset, tmp_path) -> Path:
    """A parent directory with an arbitrary name containing merged/ (Production DB layout variant)."""
    parent = tmp_path / "any_name_at_all"
    shutil.copytree(fixture_dataset, parent / "merged")
    return parent


@pytest.fixture()
def rng():
    return np.random.default_rng(0)

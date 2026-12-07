import numpy as np
import pandas as pd
import pytest
import torch

from simxrd_ml.data.paired import (
    PairedSplit,
    PairedXRDData,
    make_loader,
    normalize_split,
    resolve_dataset_root,
    structure_fraction,
)
from simxrd_ml.data.schema import KNOWN_TARGETS, TargetSpec, resolve_targets
from simxrd_ml.data.synthetic import RMS_BANDS, rms_band
from simxrd_ml.data.validation import pretraining_overlap, validate_dataset


def test_root_resolution(fixture_dataset, merged_parent):
    assert resolve_dataset_root(fixture_dataset) == fixture_dataset.resolve()
    assert resolve_dataset_root(merged_parent) == (merged_parent / "merged").resolve()
    d = PairedXRDData(merged_parent)
    assert d.perturbed.shape[1] == 3500


def test_missing_root_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_dataset_root(tmp_path)


@pytest.mark.parametrize("raw,norm", [("train", "train"), ("validation", "val"), ("val", "val"), ("test", "test")])
def test_split_normalization(raw, norm):
    assert normalize_split(raw) == norm


def test_splits_disjoint_and_mapping(fixture_dataset):
    d = PairedXRDData(fixture_dataset)
    t = resolve_targets(["strain_rms"])
    splits = {s: PairedSplit(d, s, t) for s in ("train", "val", "test")}
    sets = [set(np.unique(v.structure_index)) for v in splits.values()]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert sum(len(v) for v in splits.values()) == d.perturbed.shape[0]
    tr = splits["train"]
    b = tr[[0, 3, 1]]
    assert b["ideal"].shape == (3, 3500) and b["perturbed"].dtype == torch.float32
    # each sample's reference row is its structure's ideal row
    st = d.structures.set_index("structure_index")["ideal_xrd_row"]
    assert np.array_equal(b["ideal_row"].numpy(), st.loc[b["structure_index"].numpy()].to_numpy())
    assert np.allclose(b["ideal"].numpy(), np.asarray(d.ideal)[b["ideal_row"].numpy()])
    assert np.allclose(b["perturbed"].numpy(), np.asarray(d.perturbed)[b["xrd_row"].numpy()])
    # target scaling to model space
    assert np.allclose(b["target"][:, 0].numpy(), tr.target_values[[0, 3, 1], 0] * 100, atol=1e-6)


def test_loader_batches(fixture_dataset):
    d = PairedXRDData(fixture_dataset)
    ds = PairedSplit(d, "train", resolve_targets(["strain_rms"]))
    seen = np.concatenate([b["index"].numpy() for b in make_loader(ds, 5, shuffle=True, seed=1)])
    assert sorted(seen.tolist()) == list(range(len(ds)))


def test_structure_fraction(fixture_dataset):
    d = PairedXRDData(fixture_dataset)
    sub = structure_fraction(d, "train", 0.5, 0)
    n_tr = d.structures.query("split == 'train'").shape[0]
    assert 1 <= len(sub) <= n_tr
    assert structure_fraction(d, "train", 0.5, 0) == sub


def test_missing_target_is_masked(fixture_dataset):
    d = PairedXRDData(fixture_dataset)
    ds = PairedSplit(d, "train", [TargetSpec("crystallite_size_nm", column="does_not_exist")])
    assert not ds.target_mask.any()


def test_valid_range_enforced(fixture_dataset):
    d = PairedXRDData(fixture_dataset)
    with pytest.raises(ValueError):
        PairedSplit(d, "train", [TargetSpec("strain_rms", valid_range=(0.0, 1e-9), scale=100.0)])


def test_validation_report_ok(fixture_dataset):
    rep = validate_dataset(fixture_dataset)
    assert rep["ok"], {k: v for k, v in rep["checks"].items() if not v["ok"]}


def test_known_targets():
    assert KNOWN_TARGETS["strain_rms"].constraint == "nonnegative"
    assert KNOWN_TARGETS["strain_rms"].scale == 100.0


def test_rms_bands_boundaries():
    r = np.array([0.0, 1e-6, 0.000999, 0.001, 0.002, 0.0039999, 0.004, 0.006, 0.008, 0.02])
    b = rms_band(r)
    assert b.tolist() == ["zero", "very_low", "very_low", "low", "low_mid", "low_mid", "medium", "high", "very_high", "very_high"]
    assert [x[2] for x in RMS_BANDS][0] == "zero"


def test_pretraining_overlap(tmp_path):
    (tmp_path / "mpfull_train_ids.txt").write_text("mp-1\nmp-2\n")
    (tmp_path / "mpfull_test_ids.txt").write_text("mp-3\n")
    st = pd.DataFrame({"structure_index": [0, 1, 2, 3], "mp_id": ["mp-1", "mp-3", "mp-9", "mp-2"],
                       "split": ["train", "test", "val", "test"]})
    ov = pretraining_overlap(st, tmp_path)
    assert ov["mpfull_split"].tolist() == ["train", "test", "none", "train"]
    assert ov["mp20_split"].tolist() == ["none"] * 4


def test_block_shuffle_sampler_is_permutation():
    from simxrd_ml.data.paired import BlockShuffleSampler

    g = torch.Generator().manual_seed(0)
    idx = list(BlockShuffleSampler(103, 10, g))
    assert sorted(idx) == list(range(103))
    # each block is emitted contiguously: the block id changes exactly n_blocks - 1 times
    blocks = [i // 10 for i in idx]
    assert sum(a != b for a, b in zip(blocks, blocks[1:])) == 10

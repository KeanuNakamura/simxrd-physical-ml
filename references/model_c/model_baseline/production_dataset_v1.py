import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


DATA_ROOT = Path(
    "db_expansion/dataset_v1/"
    "production_1000x30_v1/merged"
)


def normalize_split(value):
    value = value.strip().lower()

    if value in ("val", "valid", "validation"):
        return "val"

    return value


def load_records(root=DATA_ROOT):

    # 1. Sample Metadata
    with open(root / "samples.csv", newline="") as f:
        records = list(csv.DictReader(f))

    assert len(records) == 30000

    # 2. Structure Metadata
    with open(root / "structures.csv", newline="") as f:
        structures = list(csv.DictReader(f))

    assert len(structures) == 1000

    structure_splits = {
        int(r["structure_index"]): normalize_split(r["split"])
        for r in structures
    }

    assert len(structure_splits) == 1000

    # 3. Sample-Structure Split Consistency
    seen_rows = set()

    for r in records:

        row_id = int(r["xrd_row"])
        structure_id = int(r["structure_index"])
        split = normalize_split(r["split"])

        assert row_id not in seen_rows
        assert 0 <= row_id < 30000
        assert split in ("train", "val", "test")
        assert structure_splits[structure_id] == split
        assert np.isfinite(float(r["strain_rms"]))

        seen_rows.add(row_id)
        r["split"] = split

    assert len(seen_rows) == 30000

    # 4. Expected Split Counts
    sample_counts = Counter(r["split"] for r in records)
    structure_counts = Counter(structure_splits.values())

    assert sample_counts == {
        "train": 24000,
        "val": 3000,
        "test": 3000,
    }

    assert structure_counts == {
        "train": 800,
        "val": 100,
        "test": 100,
    }

    return records


class ProductionStrainDataset(Dataset):

    def __init__(self, root, records, split):

        self.root = Path(root)
        self.split = split

        # Read-only Memory Mapping
        self.xrd = np.load(
            self.root / "perturbed_xrd.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        assert self.xrd.shape == (30000, 3500)

        selected = [
            r for r in records
            if r["split"] == split
        ]

        self.indices = np.array(
            [int(r["xrd_row"]) for r in selected],
            dtype=np.int64
        )

        # Target Scaling: strain -> 100 * strain
        self.targets = np.array(
            [float(r["strain_rms"]) for r in selected],
            dtype=np.float32
        ) * 100.0

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        row_id = self.indices[index]

        # float64 -> float32, one spectrum at a time
        spectrum = np.array(
            self.xrd[row_id],
            dtype=np.float32,
            copy=True
        )

        x = torch.from_numpy(spectrum).unsqueeze(0)

        y = torch.tensor(
            [self.targets[index]],
            dtype=torch.float32
        )

        return x, y


if __name__ == "__main__":

    records = load_records()

    print("=== Production DataLoader Test ===")

    for split in ("train", "val", "test"):

        dataset = ProductionStrainDataset(
            DATA_ROOT, records, split
        )

        print(f"{split}: {len(dataset)} samples")

        # Test는 샘플 수만 확인
        if split == "test":
            continue

        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=(split == "train"),
            num_workers=0
        )

        x, y = next(iter(loader))

        assert x.shape == (32, 1, 3500)
        assert y.shape == (32, 1)
        assert x.dtype == torch.float32
        assert y.dtype == torch.float32
        assert torch.isfinite(x).all()
        assert torch.isfinite(y).all()

        print("  X:", x.shape)
        print("  y:", y.shape)

    print("\nProduction DataLoader: PASS")

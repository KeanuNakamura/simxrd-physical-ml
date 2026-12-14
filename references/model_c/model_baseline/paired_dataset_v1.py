
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from model_baseline.production_dataset_v1 import DATA_ROOT


class PairedStrainDataset(Dataset):

    def __init__(self, split):

        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        # Convert Model split name to CSV split name
        csv_split = "validation" if split == "val" else split

        root = Path(DATA_ROOT)

        # 1. Structure -> Ideal XRD row mapping
        structure_map = {}

        with open(root / "structures.csv", newline="") as f:
            for row in csv.DictReader(f):
                sid = int(row["structure_index"])

                if sid in structure_map:
                    raise ValueError("Duplicate structure index")

                structure_map[sid] = {
                    "ideal_row": int(row["ideal_xrd_row"]),
                    "split": row["split"],
                }

        if len(structure_map) != 1000:
            raise ValueError("Unexpected structure count")

        # 2. Sample records for the requested split
        rows = []
        seen_xrd_rows = set()

        with open(root / "samples.csv", newline="") as f:
            for row in csv.DictReader(f):

                if row["split"] != csv_split:
                    continue

                sid = int(row["structure_index"])
                xrd_row = int(row["xrd_row"])

                if sid not in structure_map:
                    raise ValueError("Unknown structure index")

                if structure_map[sid]["split"] != csv_split:
                    raise ValueError("Structure split mismatch")

                if xrd_row in seen_xrd_rows:
                    raise ValueError("Duplicate XRD row")

                seen_xrd_rows.add(xrd_row)

                rows.append({
                    "structure_index": sid,
                    "xrd_row": xrd_row,
                    "ideal_row": structure_map[sid]["ideal_row"],
                    "strain_rms": float(row["strain_rms"]),
                })

        rows.sort(key=lambda row: row["xrd_row"])

        expected = {
            "train": 24000,
            "val": 3000,
            "test": 3000,
        }

        if len(rows) != expected[split]:
            raise ValueError("Unexpected sample count")

        counts = Counter(r["structure_index"] for r in rows)

        if any(count != 30 for count in counts.values()):
            raise ValueError("Expected 30 XRD per structure")

        # 3. Read-only memory-mapped XRD arrays
        self.ideal = np.load(
            root / "ideal_xrd.npy",
            mmap_mode="r"
        )

        self.perturbed = np.load(
            root / "perturbed_xrd.npy",
            mmap_mode="r"
        )

        if self.ideal.shape != (1000, 3500):
            raise ValueError("Invalid ideal XRD shape")

        if self.perturbed.shape != (30000, 3500):
            raise ValueError("Invalid perturbed XRD shape")

        self.rows = rows
        self.split = split

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        # Channel 0: Ideal XRD
        ideal_xrd = self.ideal[row["ideal_row"]]

        # Channel 1: Perturbed XRD
        perturbed_xrd = self.perturbed[row["xrd_row"]]

        # (2, 3500), copied into a writable float32 array
        x = np.stack(
            [ideal_xrd, perturbed_xrd],
            axis=0
        ).astype(np.float32)

        # Same target scaling as Model A
        y = np.array(
            [row["strain_rms"] * 100.0],
            dtype=np.float32
        )

        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
        )


"""Production DB v2 package layout (``arrays/`` + ``metadata/`` + ``structures/atoms.jsonl``), opened in place.

Differences from the v1 layout that this module absorbs:

* arrays live in ``arrays/`` and tables in ``metadata/``; rows are addressed by the *local* indices
  (``local_structure_index``, ``local_sample_index``). The source run's ``structure_index`` / ``xrd_row`` are kept
  as ``source_structure_index`` / ``source_xrd_row``.
* the package assigns no split. A structure-level split file (``structure_id, split``) is required; it is never
  drawn here.
* **edge masking**: the generator applies the 2-theta zero shift with zero fill, so the number of exactly-zero edge
  bins reveals the shift (8448/8448 samples of the representative subset). ``EDGE_MASK_BINS`` bins at both ends of
  every perturbed pattern are therefore set to zero, which hides it. Pass ``edge_mask_bins=0`` only for audits.
* derived label columns: ``dratio_alpha/beta/gamma`` (angle ratio - 1) and ``strain_rms``. The generator's own
  ``strain_a/b/c`` are the length ratios - 1.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from simxrd_ml.data.paired import PairedXRDData, normalize_split
from simxrd_ml.physics.reflections import CU_KA

EDGE_MASK_BINS = 5
RATIO_COLUMNS = ("a_ratio", "b_ratio", "c_ratio", "alpha_ratio", "beta_ratio", "gamma_ratio")
NUISANCE_COLUMNS = ("grain_size_nm", "thermal_displacement_A", "orientation_randomness_bound", "background_ratio",
                    "noise_ratio", "detector_sample_distance", "slit_half_height", "sample_half_height",
                    "zero_shift_deg")


def is_v2_layout(root: str | os.PathLike) -> bool:
    r = Path(root).expanduser()
    return (r / "arrays" / "perturbed_xrd.npy").is_file() and (r / "metadata" / "samples.csv").is_file()


class ProductionV2Data(PairedXRDData):
    """A v2 package as a ``PairedXRDData`` (same downstream interface: splits, trainer, evaluation)."""

    def __init__(self, root, split_file, grid=None, wavelength=None, edge_mask_bins: int = EDGE_MASK_BINS):
        if not split_file:
            raise ValueError("Production DB v2 packages are unsplit: set data.split_file (structure_id, split)")
        self.root = Path(root).expanduser().resolve()
        if not is_v2_layout(self.root):
            raise FileNotFoundError(f"{self.root} is not a Production DB v2 package (arrays/, metadata/)")
        self.split_file = Path(split_file)
        self.edge_mask_bins = int(edge_mask_bins)
        self._arrays = {}
        self.manifest_name, self.manifest = "manifest.json", {"schema": "simxrd-paired/2-subset"}
        self.n_bins = int(self.perturbed.shape[1])
        self.provenance = "production_v2_subset"
        self.structures, self.samples = self._load_frames()
        tt = np.asarray(self._array("two_theta.npy"))
        grid = grid or {"start": float(tt[0]), "step": round(float(tt[1] - tt[0]), 6), "n": len(tt)}
        self.grid, self.grid_source = self._resolve_grid(grid)
        if np.abs(self.grid.values - tt).max() > 1e-6:
            raise ValueError("configured grid disagrees with arrays/two_theta.npy")
        self.wavelength = CU_KA if wavelength is None else float(wavelength)

    def _array(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            self._arrays[name] = np.load(self.root / "arrays" / name, mmap_mode="r", allow_pickle=False)
        return self._arrays[name]

    @property
    def has_lattices(self) -> bool:
        return True

    def _load_frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        st = pd.read_csv(self.root / "metadata" / "structures.csv")
        sa = pd.read_csv(self.root / "metadata" / "samples.csv")
        sp = pd.read_csv(self.split_file)
        if sp["structure_id"].duplicated().any() or set(sp["structure_id"]) != set(st["structure_id"]):
            raise ValueError(f"{self.split_file} does not list every structure of {self.root} exactly once")
        for col in ("duplicate_group_id", "split_guard_group_id"):
            g = st[["structure_id", col]].merge(sp, on="structure_id").groupby(col)["split"].nunique()
            if (g > 1).any():
                raise ValueError(f"{col} groups are divided between splits")
        split = sp.set_index("structure_id")["split"].map(normalize_split)
        for df in (st, sa):
            df["source_structure_index"] = df["structure_index"]
            df["structure_index"] = df["local_structure_index"].astype(np.int64)
            df["split"] = split.loc[df["structure_id"]].to_numpy()
        st["ideal_xrd_row"] = st["structure_index"]
        sa["source_xrd_row"], sa["xrd_row"] = sa["xrd_row"], sa["local_sample_index"].astype(np.int64)
        if len(st) != self.ideal.shape[0] or len(sa) != self.perturbed.shape[0] \
                or not np.array_equal(sa["xrd_row"], np.arange(len(sa))) \
                or not np.array_equal(st["structure_index"], np.arange(len(st))):
            raise ValueError("local indices do not match the arrays")
        v = sa[["strain_a", "strain_b", "strain_c"]].to_numpy(np.float64)
        sa["strain_rms"] = np.sqrt((v**2).mean(1))
        sa["strain_mean"], sa["strain_dev"] = v.mean(1), v.std(1)
        vs = np.sort(v, axis=1)
        sa["strain_min"], sa["strain_mid"], sa["strain_max"] = vs.T
        for a in ("alpha", "beta", "gamma"):
            sa[f"dratio_{a}"] = sa[f"{a}_ratio"] - 1.0
        return st, sa

    def conventional_cells(self) -> dict[int, dict]:
        """Reference (undeformed) conventional cells, one per structure_index: lattice rows (A), fractional, numbers."""
        out = {}
        with open(self.root / "structures" / "atoms.jsonl", encoding="utf8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                c = r["conventional"]
                out[i] = {"sid": int(r["sid"]), "lattice": np.asarray(c["lattice_A"], np.float64),
                          "frac": np.asarray(c["fractional"], np.float64), "numbers": np.asarray(c["numbers"], int)}
        ids = self.structures["structure_id"].to_numpy()
        if len(out) != len(ids) or any(out[i]["sid"] != ids[i] for i in out):
            raise ValueError("atoms.jsonl order does not match structures.csv")
        return out


def open_dataset(dcfg: dict) -> PairedXRDData:
    """Dataset from a ``data:`` config block; the v2 package layout is recognised by its files."""
    root = dcfg.get("root")
    if not root:
        raise ValueError("data.root is not set (pass data.root=/path or set the referenced environment variable)")
    if is_v2_layout(root):
        return ProductionV2Data(root, dcfg.get("split_file"), grid=dcfg.get("grid"), wavelength=dcfg.get("wavelength"),
                                edge_mask_bins=int(dcfg.get("edge_mask_bins", EDGE_MASK_BINS)))
    return PairedXRDData(root, grid=dcfg.get("grid"), wavelength=dcfg.get("wavelength"))


def make_stratified_split(structures: pd.DataFrame, n_val: int, n_test: int, seed: int,
                          force: dict[int, str] | None = None) -> pd.DataFrame:
    """Structure-level split stratified by crystal system (largest-remainder allocation). ``force`` fixes the split
    of given structure_ids (overlaps with another dataset's splits)."""
    force = force or {}
    rng = np.random.default_rng(seed)
    st = structures[["structure_id", "mp_id", "crystal_system"]].copy()
    st["split"] = "train"
    for split, n in (("test", n_test), ("val", n_val)):
        counts = st["crystal_system"].value_counts().sort_index()
        quota = counts * n / len(st)
        take = np.floor(quota).astype(int)
        for s in (quota - take).sort_values(ascending=False, kind="stable").index[: n - int(take.sum())]:
            take[s] += 1
        for s, k in take.items():
            pool = st[(st["crystal_system"] == s)]
            forced = [i for i in pool["structure_id"] if force.get(i) == split]
            free = [i for i in pool.loc[pool["split"] == "train", "structure_id"] if i not in force]
            pick = forced + sorted(rng.choice(free, size=k - len(forced), replace=False).tolist())
            st.loc[st["structure_id"].isin(pick), "split"] = split
    return st

"""Paired ideal/perturbed XRD datasets in the ``simxrd-paired/1`` schema (Production DB v1 layout).

* ``resolve_dataset_root``: the root holds the files directly or a ``merged/`` sub-directory; the directory
  name is never interpreted.
* ``PairedXRDData``: opens ``ideal_xrd.npy`` / ``perturbed_xrd.npy`` read-only with ``mmap_mode="r"`` (never
  copied, never written), loads the two CSVs, normalizes and cross-checks splits, range-checks row indices and
  resolves the angular grid (config → manifest → Production DB v1 default, else error).
* ``PairedSplit``: one split as a map-style dataset whose ``__getitem__`` takes a *list* of indices and reads
  the batch with one sorted, de-duplicated fancy-index per array.
* ``make_loader``: DataLoader over ``BatchSampler(base_sampler)``; the base sampler's ``generator`` is
  re-seeded per epoch by the trainer. ``shuffle_block > 1`` selects the locality-aware ``BlockShuffleSampler``.

See docs/DATA_FORMAT.md.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, Sampler, SequentialSampler

from simxrd_ml.data.schema import TargetSpec
from simxrd_ml.preprocessing.grid import PRODUCTION_V1_GRID, AngularGrid

SCHEMA = "simxrd-paired/1"
ARRAY_FILES = ("ideal_xrd.npy", "perturbed_xrd.npy")
CSV_FILES = ("structures.csv", "samples.csv")
REQUIRED_FILES = ARRAY_FILES + CSV_FILES
LATTICE_FILES = ("lattice_before.npy", "lattice_after.npy")
MANIFESTS = ("dataset_manifest.json", "merge_manifest.json")
STRUCTURE_COLUMNS = ("structure_index", "ideal_xrd_row", "split")
SAMPLE_COLUMNS = ("xrd_row", "structure_index", "split")
SPLITS = ("train", "val", "test")
_SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
                  "dev": "val", "test": "test", "testing": "test"}


# --------------------------------------------------------------------------------------------- helpers
def normalize_split(s) -> str:
    """'validation'/'valid' → 'val' etc. Unknown labels raise ValueError (splits are never re-drawn)."""
    key = str(s).strip().lower()
    if key not in _SPLIT_ALIASES:
        raise ValueError(f"Unknown split label {s!r} (expected one of {sorted(_SPLIT_ALIASES)})")
    return _SPLIT_ALIASES[key]


def _has_files(d: Path) -> bool:
    return all((d / f).is_file() for f in REQUIRED_FILES)


def resolve_dataset_root(root: str | os.PathLike) -> Path:
    """Directory that directly contains the dataset files: ``root`` itself or ``root/merged``."""
    if root is None or str(root) == "":
        raise FileNotFoundError("Dataset root is not set")
    r = Path(root).expanduser()
    for cand in (r, r / "merged"):
        if cand.is_dir() and _has_files(cand):
            return cand.resolve()
    missing = [f for f in REQUIRED_FILES if not (r / f).is_file()]
    raise FileNotFoundError(f"No paired XRD dataset at {r} (nor {r / 'merged'}); missing {missing}")


def read_manifest(root: Path) -> tuple[str | None, dict]:
    for name in MANIFESTS:
        p = Path(root) / name
        if p.is_file():
            with open(p) as f:
                return name, json.load(f)
    return None, {}


def grid_from_spec(spec) -> AngularGrid:
    """AngularGrid from an AngularGrid or a dict {start, step, n} (``stop_inclusive`` is cross-checked)."""
    if isinstance(spec, AngularGrid):
        return spec
    if isinstance(spec, dict):
        missing = {"start", "step", "n"} - set(spec)
        if missing:
            raise ValueError(f"Grid spec needs start, step, n; missing {sorted(missing)} in {spec}")
        g = AngularGrid(float(spec["start"]), float(spec["step"]), int(spec["n"]))
        stop = spec.get("stop_inclusive")
        if stop is not None and abs(float(stop) - g.stop) > 1e-6 * max(1.0, abs(g.stop)):
            raise ValueError(f"Grid spec inconsistent: stop_inclusive={stop} but start+step*(n-1)={g.stop}")
        return g
    raise TypeError(f"Cannot interpret grid spec {spec!r}")


def _same_grid(a: AngularGrid, b: AngularGrid) -> bool:
    return a.n == b.n and np.isclose(a.start, b.start, atol=1e-9) and np.isclose(a.step, b.step, rtol=1e-9)


@dataclass
class DatasetInfo:
    root: str
    schema: str
    provenance: str
    manifest: str | None
    grid: dict
    grid_source: str
    wavelength: float | None
    n_structures: int
    n_samples: int
    n_bins: int
    dtype: str
    has_lattices: bool
    structures_per_split: dict = field(default_factory=dict)
    samples_per_split: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------------- dataset
class PairedXRDData:
    """A paired dataset opened in place (read-only memory maps + metadata frames)."""

    def __init__(self, root: str | os.PathLike, grid=None, wavelength: float | None = None):
        self.root = resolve_dataset_root(root)
        self.manifest_name, self.manifest = read_manifest(self.root)
        self._arrays: dict[str, np.ndarray] = {}
        ideal, pert = self.ideal, self.perturbed
        if ideal.ndim != 2 or pert.ndim != 2:
            raise ValueError(f"ideal/perturbed arrays must be 2-D, got {ideal.shape} and {pert.shape}")
        if ideal.shape[1] != pert.shape[1]:
            raise ValueError(f"ideal and perturbed patterns have different lengths: {ideal.shape} vs {pert.shape}")
        self.n_bins = int(pert.shape[1])

        if self.manifest.get("provenance"):
            self.provenance = str(self.manifest["provenance"])
        elif self.manifest_name == "merge_manifest.json":
            self.provenance = "production"
        else:
            self.provenance = "unknown"

        self.structures, self.samples = self._load_frames()
        self.grid, self.grid_source = self._resolve_grid(grid)
        if wavelength is not None:
            self.wavelength = float(wavelength)
        elif self.manifest.get("wavelength") is not None:
            self.wavelength = float(self.manifest["wavelength"])
        else:
            self.wavelength = None  # unconfirmed (Production DB v1/v2); adapters assume the pretraining value

    # -------------------------------------------------------------- arrays (lazy, re-opened after pickling)
    def _array(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            self._arrays[name] = np.load(self.root / name, mmap_mode="r")
        return self._arrays[name]

    @property
    def ideal(self) -> np.ndarray:
        return self._array("ideal_xrd.npy")

    @property
    def perturbed(self) -> np.ndarray:
        return self._array("perturbed_xrd.npy")

    def __getstate__(self):  # DataLoader workers: never pickle memory maps (that would copy the data)
        st = dict(self.__dict__)
        st["_arrays"] = {}
        return st

    @property
    def has_lattices(self) -> bool:
        return all((self.root / f).is_file() for f in LATTICE_FILES)

    def lattices(self, rows) -> tuple[np.ndarray, np.ndarray]:
        """(lattice_before, lattice_after) of the given xrd rows, shape (n, 3, 3), rows = lattice vectors.

        Lattices are labels/analysis data only; they are never model inputs.
        """
        if not self.has_lattices:
            raise FileNotFoundError(f"{self.root} has no {LATTICE_FILES}")
        rows = np.asarray(rows, dtype=np.int64)
        uniq, inv = np.unique(rows, return_inverse=True)
        out = []
        for f in LATTICE_FILES:
            a = self._array(f)
            if a.shape[1:] != (3, 3) or a.shape[0] != self.perturbed.shape[0]:
                raise ValueError(f"{f} has shape {a.shape}, expected ({self.perturbed.shape[0]}, 3, 3)")
            out.append(np.asarray(a[uniq], dtype=np.float64)[inv])
        return out[0], out[1]

    # -------------------------------------------------------------- metadata
    def _load_frames(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        st = pd.read_csv(self.root / "structures.csv")
        sa = pd.read_csv(self.root / "samples.csv")
        for name, df, cols in (("structures.csv", st, STRUCTURE_COLUMNS), ("samples.csv", sa, SAMPLE_COLUMNS)):
            miss = [c for c in cols if c not in df.columns]
            if miss:
                raise ValueError(f"{name} is missing required columns {miss}")
        st["split"] = st["split"].map(normalize_split)
        sa["split"] = sa["split"].map(normalize_split)
        axes = ["strain_a", "strain_b", "strain_c"]
        if all(c in sa.columns for c in axes):  # derived, label-only columns (never written back to disk)
            v = sa[axes].to_numpy(np.float64)
            sa["strain_mean"], sa["strain_dev"] = v.mean(1), v.std(1)
            vs = np.sort(v, axis=1)  # axis labels are a convention; the sorted strains are not
            sa["strain_min"], sa["strain_mid"], sa["strain_max"] = vs[:, 0], vs[:, 1], vs[:, 2]
            angles = [f"delta_{k}" for k in ("alpha", "beta", "gamma")]
            if "hydrostatic_strain" not in sa.columns and all(c in sa.columns for c in angles) \
                    and float(np.abs(sa[angles].to_numpy(np.float64)).max()) < 1e-9:
                # cell angles unchanged, so V1/V0 is exactly the product of the axis stretches
                sa["hydrostatic_strain"] = np.cbrt(np.prod(1.0 + v, axis=1)) - 1.0
        for c in ("structure_index", "ideal_xrd_row"):
            st[c] = st[c].astype(np.int64)
        for c in ("xrd_row", "structure_index"):
            sa[c] = sa[c].astype(np.int64)
        if st["structure_index"].duplicated().any():
            raise ValueError("structures.csv: structure_index is not unique")
        if sa["xrd_row"].duplicated().any():
            raise ValueError("samples.csv: xrd_row is not unique")
        S, N = self.ideal.shape[0], self.perturbed.shape[0]
        bad = ~st["ideal_xrd_row"].between(0, S - 1)
        if bad.any():
            raise ValueError(f"structures.csv: {int(bad.sum())} ideal_xrd_row values outside [0, {S})")
        bad = ~sa["xrd_row"].between(0, N - 1)
        if bad.any():
            raise ValueError(f"samples.csv: {int(bad.sum())} xrd_row values outside [0, {N})")
        st_split = st.set_index("structure_index")["split"]
        unknown = ~sa["structure_index"].isin(st_split.index)
        if unknown.any():
            raise ValueError(f"samples.csv: {int(unknown.sum())} samples reference unknown structure_index values")
        disagree = sa["split"].to_numpy() != st_split.loc[sa["structure_index"]].to_numpy()
        if disagree.any():
            raise ValueError(f"Split disagreement between samples.csv and structures.csv for {int(disagree.sum())} "
                             "samples (splits must be structure-level and are never re-drawn)")
        return st, sa

    def _resolve_grid(self, grid) -> tuple[AngularGrid, str]:
        man = self.manifest.get("grid")
        man_grid = grid_from_spec(man) if man is not None else None
        if grid is not None:
            g, src = grid_from_spec(grid), "config"
            if man_grid is not None and not _same_grid(g, man_grid):
                raise ValueError(f"Config grid {g.to_dict()} disagrees with the dataset manifest grid "
                                 f"{man_grid.to_dict()} ({self.root})")
        elif man_grid is not None:
            g, src = man_grid, "manifest"
        elif self.provenance == "production" and self.n_bins == PRODUCTION_V1_GRID.n:
            g, src = PRODUCTION_V1_GRID, "production_v1_default"
        else:
            raise ValueError(f"Cannot determine the angular grid of {self.root} (provenance {self.provenance!r}, "
                             f"{self.n_bins} bins): set data.grid: {{start, step, n}} explicitly")
        if g.n != self.n_bins:
            raise ValueError(f"Grid has {g.n} points but the patterns have {self.n_bins} bins")
        return g, src

    def split_structures(self, split: str) -> np.ndarray:
        split = normalize_split(split)
        return np.sort(self.structures.loc[self.structures["split"] == split, "structure_index"].to_numpy())

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            root=str(self.root), schema=str(self.manifest.get("schema", SCHEMA)), provenance=self.provenance,
            manifest=self.manifest_name, grid=self.grid.to_dict(), grid_source=self.grid_source,
            wavelength=self.wavelength, n_structures=int(self.ideal.shape[0]), n_samples=int(self.perturbed.shape[0]),
            n_bins=self.n_bins, dtype=str(self.perturbed.dtype), has_lattices=self.has_lattices,
            structures_per_split={k: int(v) for k, v in self.structures["split"].value_counts().items()},
            samples_per_split={k: int(v) for k, v in self.samples["split"].value_counts().items()},
        )

    def __repr__(self) -> str:
        return (f"PairedXRDData({self.root}, provenance={self.provenance}, ideal={self.ideal.shape}, "
                f"perturbed={self.perturbed.shape}, grid={self.grid})")


# --------------------------------------------------------------------------------------------- split
class PairedSplit(Dataset):
    """One split. Index i refers to ``frame.iloc[i]`` (rows sorted by ``xrd_row``).

    ``target_values`` (n, K) are physical units with 0.0 where ``target_mask`` is False (never imputed into the
    loss: masked entries carry zero weight); batches carry ``target`` in model space (physical × scale).
    """

    def __init__(self, data: PairedXRDData, split: str, targets: list[TargetSpec], subset_structures=None,
                 max_samples: int | None = None, source_splits: tuple[str, ...] | None = None,
                 reference: str = "ideal", reflections: dict | None = None, max_reflections: int = 192,
                 symmetry_orbit: bool = False):
        self.data = data
        self.split = normalize_split(split)
        self.targets = list(targets)
        sa = data.samples
        # source_splits: draw the rows from these original splits instead (structure-level cross-validation
        # inside train+val; combined with subset_structures). The test split can never be a source for another.
        sources = tuple(normalize_split(x) for x in source_splits) if source_splits else (self.split,)
        if "test" in sources and self.split != "test":
            raise ValueError("test rows cannot be used as a source for a non-test split")
        frame = sa[sa["split"].isin(sources)]
        if subset_structures is not None:
            frame = frame[frame["structure_index"].isin(np.asarray(list(subset_structures), dtype=np.int64))]
        # reflections: {structure_index: ReferenceCrystal}. Structures without an indexed reference are dropped
        # (their Miller indices would not correspond to the dataset's axes); the coverage is recorded.
        self.reflection_coverage = None
        if reflections is not None:
            n_all = frame["structure_index"].nunique()
            frame = frame[frame["structure_index"].isin(list(reflections))]
            self.reflection_coverage = {"structures_with_reflections": int(frame["structure_index"].nunique()),
                                        "structures": int(n_all)}
        frame = frame.sort_values("xrd_row", kind="stable")
        if max_samples is not None and len(frame) > int(max_samples):
            # deterministic, evenly spaced subset (keeps every region of the split, hence most structures)
            keep = np.unique(np.round(np.linspace(0, len(frame) - 1, int(max_samples))).astype(np.int64))
            frame = frame.iloc[keep]
        st = data.structures.set_index("structure_index")
        frame = frame.reset_index(drop=True).copy()
        frame["ideal_xrd_row"] = st.loc[frame["structure_index"], "ideal_xrd_row"].to_numpy()
        for c in ("mp_id", "crystal_system"):
            if c not in frame.columns and c in st.columns:
                frame[c] = st.loc[frame["structure_index"], c].to_numpy()
        self.frame = frame
        self.rows = frame["xrd_row"].to_numpy(np.int64)
        self.structure_index = frame["structure_index"].to_numpy(np.int64)
        self.ideal_rows = frame["ideal_xrd_row"].to_numpy(np.int64)
        self.scales = np.array([t.scale for t in self.targets], dtype=np.float64)
        self.target_values, self.target_mask = self._targets(frame)
        # reference = "zero_strain": the reference channel is the *measured-like* zero-strain pattern of the same
        # structure (a row of the perturbed array) instead of the simulated ideal stick pattern.
        if reference not in ("ideal", "zero_strain"):
            raise ValueError(f"data.reference must be 'ideal' or 'zero_strain', got {reference!r}")
        self.reference = reference
        self.reference_rows = None
        if reference == "zero_strain":
            if "strain_rms" not in sa.columns:
                raise ValueError("reference=zero_strain needs a strain_rms column")
            zero = sa[sa["strain_rms"] == 0.0].drop_duplicates("structure_index").set_index("structure_index")["xrd_row"]
            missing = set(self.structure_index.tolist()) - set(zero.index.tolist())
            if missing:
                raise ValueError(f"{len(missing)} structures have no zero-strain pattern to use as reference")
            self.reference_rows = zero.loc[self.structure_index].to_numpy(np.int64)

        self.refl = None
        self.orbit_values = None
        if reflections is not None:
            self._build_reflections(reflections, int(max_reflections), bool(symmetry_orbit))

    def _build_reflections(self, crystals: dict, kmax: int, symmetry_orbit: bool) -> None:
        from simxrd_ml.physics.reflections import (
            cell_params,
            cell_sensitivity,
            orbit_cells,
            select_reflections,
        )

        uniq = np.unique(self.structure_index)
        pos = {int(s): i for i, s in enumerate(uniq)}
        tt = np.zeros((len(uniq), kmax), np.float32)
        wt = np.zeros((len(uniq), kmax), np.float32)
        sens = np.zeros((len(uniq), kmax, 6), np.float32)
        mask = np.zeros((len(uniq), kmax), bool)
        wavelength = 1.54184 if self.data.wavelength is None else float(self.data.wavelength)
        for s, i in pos.items():
            c = crystals[s]
            sel = select_reflections(c, kmax)
            n = len(sel)
            tt[i, :n] = 2 * np.degrees(np.arcsin(wavelength / (2 * c.d0[sel])))
            wt[i, :n] = c.intensity[c.peak[sel]] / max(float(c.intensity.max()), 1e-12)
            sens[i, :n] = cell_sensitivity(c.hkl[sel], c.G0)
            mask[i, :n] = True
        self.refl = {"tt": tt, "weight": wt, "sens": sens, "mask": mask}
        self.refl_row = np.array([pos[int(s)] for s in self.structure_index], np.int64)
        if not symmetry_orbit:
            return
        # Every symmetry-equivalent label vector of each sample. Targets that name an axis (strain_a/b/c,
        # delta_alpha/beta/gamma) change with the axis choice; all other targets are treated as invariant.
        ax, an = ["strain_a", "strain_b", "strain_c"], ["delta_alpha", "delta_beta", "delta_gamma"]
        names = [t.name for t in self.targets]
        if not all(c in self.frame.columns for c in ax):
            raise ValueError("symmetry_orbit needs strain_a/b/c columns")
        has_angles = all(c in self.frame.columns for c in an)
        ratio_an = ["dratio_alpha", "dratio_beta", "dratio_gamma"]  # angle ratio - 1 (Production DB v2 targets)
        angle_targets = any(n in an or n in ratio_an for n in names)
        eps = self.frame[ax].to_numpy(np.float64)
        dang = self.frame[an].to_numpy(np.float64) if has_angles else np.zeros_like(eps)
        images, m_max = [], 1
        for s in uniq:
            rows = np.flatnonzero(self.structure_index == s)
            e_img, d_img = orbit_cells(crystals[int(s)], eps[rows], dang[rows])
            ang0 = cell_params(crystals[int(s)].G0)[3:]
            for j, r in enumerate(rows):
                e, d = e_img[j], d_img[j]
                if not angle_targets:  # angles are not predicted: keep the descriptions with the labelled angles
                    ok = np.abs(d - dang[r]).max(-1) < 1e-6
                    e, d = e[ok], d[ok]
                both = np.unique(np.round(np.concatenate([e, d], 1), 10), axis=0)
                vals = np.repeat(self.target_values[r][None], len(both), 0)
                for k, n in enumerate(names):
                    if n in ax:
                        vals[:, k] = both[:, ax.index(n)]
                    elif n in an:
                        vals[:, k] = both[:, 3 + an.index(n)]
                    elif n in ratio_an:
                        j3 = ratio_an.index(n)
                        vals[:, k] = both[:, 3 + j3] / ang0[j3]
                images.append((r, vals))
                m_max = max(m_max, len(vals))
        orb = np.repeat(self.target_values[:, None, :], m_max, 1)  # padded with the labelled vector itself
        for r, vals in images:
            orb[r, : len(vals)] = vals
        self.orbit_values = orb

    def _targets(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n, k = len(frame), len(self.targets)
        vals = np.zeros((n, k), dtype=np.float64)
        mask = np.zeros((n, k), dtype=bool)
        for j, t in enumerate(self.targets):
            col = t.column or t.name
            if col not in frame.columns:
                continue
            v = pd.to_numeric(frame[col], errors="coerce").to_numpy(np.float64)
            m = np.isfinite(v)
            if f"{col}_mask" in frame.columns:
                m &= frame[f"{col}_mask"].fillna(False).astype(bool).to_numpy()
            if t.valid_range is not None and m.any():
                lo, hi = t.valid_range
                bad = m & ((v < lo) | (v > hi))
                if bad.any():
                    raise ValueError(f"Target {t.name} (column {col}, split {self.split}): {int(bad.sum())} values "
                                     f"outside valid_range [{lo}, {hi}] (min {v[m].min():.6g}, max {v[m].max():.6g}); "
                                     "check units")
            vals[:, j] = np.where(m, v, 0.0)
            mask[:, j] = m
        return vals, mask

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _read(arr: np.ndarray, rows: np.ndarray) -> torch.Tensor:
        uniq, inv = np.unique(rows, return_inverse=True)  # one sorted, de-duplicated read per batch
        return torch.from_numpy(np.asarray(arr[uniq], dtype=np.float32)[inv])

    def _read_perturbed(self, rows: np.ndarray) -> torch.Tensor:
        y = self._read(self.data.perturbed, rows)
        m = int(getattr(self.data, "edge_mask_bins", 0))  # Production DB v2: hide the zero-shift fill (production_v2.py)
        if m:
            y[:, :m] = 0.0
            y[:, -m:] = 0.0
        return y

    def __getitem__(self, idx) -> dict:
        idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))
        if idx.ndim != 1:
            raise IndexError("PairedSplit expects a 1-D list of indices")
        if idx.size and (idx.min() < -len(self) or idx.max() >= len(self)):
            raise IndexError(f"index out of range for split of length {len(self)}")
        idx = idx % max(len(self), 1)
        rows, irows = self.rows[idx], self.ideal_rows[idx]
        extra = {}
        if self.refl is not None:
            rr = self.refl_row[idx]
            extra = {f"refl_{k}": torch.from_numpy(v[rr]) for k, v in self.refl.items()}
        if self.orbit_values is not None:
            extra["target_orbit"] = torch.from_numpy((self.orbit_values[idx] * self.scales).astype(np.float32))
        return {
            **extra,
            "ideal": (self._read(self.data.ideal, irows) if self.reference_rows is None
                      else self._read_perturbed(self.reference_rows[idx])),
            "perturbed": self._read_perturbed(rows),
            "target": torch.from_numpy((self.target_values[idx] * self.scales).astype(np.float32)),
            "target_mask": torch.from_numpy(self.target_mask[idx].copy()),
            "xrd_row": torch.from_numpy(rows.copy()),
            "structure_index": torch.from_numpy(self.structure_index[idx].copy()),
            "ideal_row": torch.from_numpy(irows.copy()),
            "index": torch.from_numpy(idx.copy()),
        }


# --------------------------------------------------------------------------------------------- sampling
class BlockShuffleSampler(Sampler):
    """Shuffle contiguous blocks of indices, then indices within each block (locality-aware shuffling).

    Every index appears exactly once per pass; the blocks are emitted contiguously, so a batch touches few
    contiguous regions of a memory-mapped array (rows of a split are sorted by ``xrd_row``).
    """

    def __init__(self, n: int, block: int, generator: torch.Generator | None = None):
        if block < 1:
            raise ValueError("block must be >= 1")
        self.n, self.block, self.generator = int(n), int(block), generator

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        g = self.generator
        n_blocks = (self.n + self.block - 1) // self.block
        for b in torch.randperm(n_blocks, generator=g).tolist():
            s, e = b * self.block, min((b + 1) * self.block, self.n)
            yield from (s + torch.randperm(e - s, generator=g)).tolist()


def make_loader(ds, batch_size: int, shuffle: bool, seed: int = 0, num_workers: int = 0, drop_last: bool = False,
                pin_memory: bool = False, shuffle_block: int = 1) -> DataLoader:
    """DataLoader yielding whole batches from ``ds[list_of_indices]``.

    ``loader.sampler`` is the BatchSampler and ``loader.sampler.sampler`` the base sampler, whose ``generator``
    can be replaced (the trainer re-seeds it every epoch for exact resume).
    """
    n = len(ds)
    if shuffle:
        g = torch.Generator().manual_seed(int(seed))
        base = BlockShuffleSampler(n, shuffle_block, g) if shuffle_block and shuffle_block > 1 else \
            RandomSampler(range(n), generator=g)
    else:
        base = SequentialSampler(range(n))
    bs = BatchSampler(base, int(batch_size), drop_last=drop_last)
    return DataLoader(ds, sampler=bs, batch_size=None, num_workers=int(num_workers), pin_memory=pin_memory,
                      persistent_workers=False)


def structure_fraction(data: PairedXRDData, split: str, frac: float, seed: int = 0) -> list[int]:
    """Deterministic random subset of a split's structures (data-efficiency curves; val/test stay fixed)."""
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {frac}")
    ids = data.split_structures(split)
    if ids.size == 0:
        return []
    k = min(ids.size, max(1, int(round(frac * ids.size))))
    pick = np.random.default_rng(seed).choice(ids, size=k, replace=False)
    return sorted(int(i) for i in pick)


def cv_fold_structures(data: PairedXRDData, folds: int, fold: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """Structure-level K-fold inside train+val (test structures are never included). Returns (train, val) ids.

    Used to confirm model rankings without reusing the single validation split for every decision.
    """
    if not (folds >= 2 and 0 <= fold < folds):
        raise ValueError(f"need folds >= 2 and 0 <= fold < folds, got {folds}, {fold}")
    ids = np.concatenate([data.split_structures("train"), data.split_structures("val")])
    perm = np.random.default_rng(seed).permutation(np.sort(ids))
    parts = np.array_split(perm, folds)
    val = sorted(int(i) for i in parts[fold])
    train = sorted(int(i) for j, part in enumerate(parts) if j != fold for i in part)
    return train, val

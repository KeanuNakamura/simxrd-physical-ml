"""Synthetic paired-XRD generator (development data, tests and the controlled four-grid study).

Writes the ``simxrd-paired/1`` schema (docs/DATA_FORMAT.md §1) plus ``dataset_manifest.json`` with grid,
wavelength, profile and **provenance** (``synthetic_dev`` / ``fixture``; ``production`` is refused), so that
synthetic numbers cannot be mistaken for Production DB results.

* Structures (pymatgen mode): 14 pymatgen-bundled Materials Project test structures, 24 literature
  prototypes and 2 labelled fictitious triclinic cells, all 7 crystal systems, conventional standard cells.
  ``lattice_only: true`` uses 9 built-in lattices (one or two per crystal system) and needs no pymatgen:
  peak positions are exact, intensities are not physical (``simulate.lattice_only_peaks``).
* Perturbations: sample 0 of every structure is an exact zero-strain copy of the reference; the others are
  ``hydrostatic`` / ``uniaxial`` / ``anisotropic`` axis strains (cell angles fixed, Production DB v1 style)
  with RMS up to ``max_rms`` and a fraction ``small_fraction`` below ``small_max``.
* Labels come from ``physics.strain.strain_labels(L0, L1)`` (strain_i = |a_i'|/|a_i| - 1, RMS, hydrostatic,
  angle changes, canonical Green–Lagrange components).
* Multi-grid rendering: the *same* peak list of every (structure, perturbation) is rendered onto each grid in
  ``grids``; every grid gets its own dataset directory with identical structures, perturbations and splits.
* Splits are structure-level, stratified by crystal system, deterministic in ``seed``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from simxrd_ml.data.simulate import ProfileConfig, lattice_only_peaks, pymatgen_peaks, render_pattern
from simxrd_ml.physics.strain import apply_axis_strain, strain_labels
from simxrd_ml.preprocessing.grid import CU_KA_PYMATGEN, AngularGrid
from simxrd_ml.utils.io import atomic_write_json

# (lower inclusive, upper exclusive, name). "zero" is exact zero (|r| <= 1e-12). Mirrors the rms_group
# naming of Production DB v1; used for evaluation bands (metrics.evaluate_predictions → by_rms_band_eval).
RMS_BANDS: list[tuple[float, float, str]] = [
    (0.0, 0.0, "zero"),
    (0.0, 0.001, "very_low"),
    (0.001, 0.002, "low"),
    (0.002, 0.004, "low_mid"),
    (0.004, 0.006, "medium"),
    (0.006, 0.008, "high"),
    (0.008, float("inf"), "very_high"),
]
ZERO_TOL = 1e-12


def rms_band(r) -> np.ndarray:
    """Band name per RMS strain value (object array)."""
    r = np.abs(np.atleast_1d(np.asarray(r, dtype=np.float64)))
    out = np.full(r.shape, RMS_BANDS[-1][2], dtype=object)
    done = r <= ZERO_TOL
    out[done] = "zero"
    for _lo, hi, name in RMS_BANDS[1:]:
        sel = ~done & (r < hi)
        out[sel] = name
        done |= sel
    out[~np.isfinite(r)] = "nan"
    return out


# --------------------------------------------------------------------------------------------- structures
def lattice_from_parameters(a, b, c, alpha, beta, gamma) -> np.ndarray:
    """Rows a, b, c (Å) in the standard setting (a ∥ x, b in the xy-plane)."""
    al, be, ga = np.deg2rad([alpha, beta, gamma])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(c**2 - cx**2 - cy**2)
    return np.array([[a, 0.0, 0.0], [b * np.cos(ga), b * np.sin(ga), 0.0], [cx, cy, cz]])


# Lattice-only fixture lattices: (name, crystal_system, (a, b, c, alpha, beta, gamma))
LATTICE_PROTOTYPES = [
    ("fixture_cubic_1", "cubic", (4.05, 4.05, 4.05, 90, 90, 90)),
    ("fixture_cubic_2", "cubic", (5.43, 5.43, 5.43, 90, 90, 90)),
    ("fixture_tetragonal", "tetragonal", (3.90, 3.90, 6.20, 90, 90, 90)),
    ("fixture_orthorhombic_1", "orthorhombic", (4.00, 5.30, 6.90, 90, 90, 90)),
    ("fixture_orthorhombic_2", "orthorhombic", (3.60, 7.80, 5.10, 90, 90, 90)),
    ("fixture_hexagonal", "hexagonal", (3.20, 3.20, 5.20, 90, 90, 120)),
    ("fixture_trigonal", "trigonal", (4.90, 4.90, 13.00, 90, 90, 120)),
    ("fixture_monoclinic", "monoclinic", (5.10, 5.20, 5.30, 90, 99.2, 90)),
    ("fixture_triclinic", "triclinic", (4.30, 5.60, 6.10, 82, 77, 85)),
]

# pymatgen-bundled Materials Project test structures (pymatgen/util/structures/<name>.json)
BUNDLED = ["BaNiO3", "CsCl", "Graphite", "K2O2", "La2CoO4F", "Li2O", "LiFePO4", "NaFePO4", "Pb2TiZrO6", "Si",
           "SiO2", "SrTiO3", "TiO2", "VO2"]

# Literature prototypes: (name, space group, (a, b, c, alpha, beta, gamma), species, fractional coordinates)
PROTOTYPES = [
    ("Cu_fcc", 225, (3.615, 3.615, 3.615, 90, 90, 90), ["Cu"], [[0, 0, 0]]),
    ("Fe_bcc", 229, (2.866, 2.866, 2.866, 90, 90, 90), ["Fe"], [[0, 0, 0]]),
    ("NaCl_rocksalt", 225, (5.640, 5.640, 5.640, 90, 90, 90), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
    ("ZnS_sphalerite", 216, (5.409, 5.409, 5.409, 90, 90, 90), ["Zn", "S"], [[0, 0, 0], [0.25, 0.25, 0.25]]),
    ("CaF2_fluorite", 225, (5.463, 5.463, 5.463, 90, 90, 90), ["Ca", "F"], [[0, 0, 0], [0.25, 0.25, 0.25]]),
    ("Cr3Si_A15", 223, (4.560, 4.560, 4.560, 90, 90, 90), ["Si", "Cr"], [[0, 0, 0], [0.25, 0, 0.5]]),
    ("Cu3Au_L12", 221, (3.750, 3.750, 3.750, 90, 90, 90), ["Au", "Cu"], [[0, 0, 0], [0, 0.5, 0.5]]),
    ("Mg_hcp", 194, (3.209, 3.209, 5.211, 90, 90, 120), ["Mg"], [[1 / 3, 2 / 3, 0.25]]),
    ("ZnO_wurtzite", 186, (3.250, 3.250, 5.207, 90, 90, 120), ["Zn", "O"], [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.382]]),
    ("MoS2_2H", 194, (3.160, 3.160, 12.290, 90, 90, 120), ["Mo", "S"], [[1 / 3, 2 / 3, 0.25], [1 / 3, 2 / 3, 0.621]]),
    ("WC", 187, (2.906, 2.906, 2.837, 90, 90, 120), ["W", "C"], [[0, 0, 0], [1 / 3, 2 / 3, 0.5]]),
    ("Al2O3_corundum", 167, (4.759, 4.759, 12.991, 90, 90, 120), ["Al", "O"], [[0, 0, 0.3523], [0.3064, 0, 0.25]]),
    ("Bi_A7", 166, (4.546, 4.546, 11.862, 90, 90, 120), ["Bi"], [[0, 0, 0.2339]]),
    ("CdI2", 164, (4.240, 4.240, 6.840, 90, 90, 120), ["Cd", "I"], [[0, 0, 0], [1 / 3, 2 / 3, 0.25]]),
    ("SiO2_alpha_quartz", 154, (4.913, 4.913, 5.405, 90, 90, 120), ["Si", "O"],
     [[0.4697, 0, 0], [0.4135, 0.2669, 0.1191]]),
    ("CuAu_L10", 123, (2.850, 2.850, 3.710, 90, 90, 90), ["Cu", "Au"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
    ("In_tetragonal", 139, (3.253, 3.253, 4.947, 90, 90, 90), ["In"], [[0, 0, 0]]),
    ("BaFe2As2", 139, (3.960, 3.960, 13.020, 90, 90, 90), ["Ba", "Fe", "As"], [[0, 0, 0], [0, 0.5, 0.25], [0, 0, 0.354]]),
    ("SnS_herzenbergite", 62, (11.200, 3.990, 4.330, 90, 90, 90), ["Sn", "S"],
     [[0.118, 0.25, 0.121], [0.855, 0.25, 0.479]]),
    ("U_alpha", 63, (2.854, 5.869, 4.955, 90, 90, 90), ["U"], [[0, 0.1025, 0.25]]),
    ("FeS2_marcasite", 58, (4.443, 5.425, 3.387, 90, 90, 90), ["Fe", "S"], [[0, 0, 0], [0.2, 0.378, 0]]),
    ("CaCl2", 58, (6.240, 6.430, 4.200, 90, 90, 90), ["Ca", "Cl"], [[0, 0, 0], [0.275, 0.325, 0]]),
    ("ZrO2_baddeleyite", 14, (5.150, 5.210, 5.310, 90, 99.2, 90), ["Zr", "O", "O"],
     [[0.2754, 0.0395, 0.2083], [0.0700, 0.3317, 0.3447], [0.4496, 0.7569, 0.4792]]),
    ("Ga2O3_beta", 12, (12.230, 3.040, 5.800, 90, 103.7, 90), ["Ga", "Ga", "O", "O", "O"],
     [[0.0904, 0, 0.7948], [0.3414, 0, 0.6857], [0.1674, 0, 0.1011], [0.4957, 0, 0.2553], [0.8279, 0, 0.4365]]),
]

# Labelled fictitious cells (no real compound): (name, space group, parameters, species, coordinates)
FICTITIOUS = [
    ("fictitious_triclinic_1", 2, (4.30, 5.60, 6.10, 82, 77, 85), ["Ca", "O"], [[0.1, 0.2, 0.3], [0.4, 0.15, 0.7]]),
    ("fictitious_triclinic_2", 1, (5.00, 6.20, 7.10, 95, 103, 88), ["K", "Br", "Mg"],
     [[0, 0, 0], [0.45, 0.3, 0.55], [0.2, 0.7, 0.1]]),
]


def _structure_catalog() -> list[dict]:
    """pymatgen structures (conventional standard cells) with metadata."""
    import pymatgen
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    out = []
    sdir = Path(list(pymatgen.__path__)[0]) / "util" / "structures"
    items = [("pymatgen_bundled_mp", n, Structure.from_dict(json.loads((sdir / f"{n}.json").read_text())))
             for n in BUNDLED]
    for src, table in (("literature_prototype", PROTOTYPES), ("fictitious", FICTITIOUS)):
        for name, sg, par, species, coords in table:
            items.append((src, name, Structure.from_spacegroup(sg, Lattice.from_parameters(*par), species, coords)))
    for src, name, s in items:
        sga = SpacegroupAnalyzer(s, symprec=0.01)
        conv = sga.get_conventional_standard_structure()
        out.append({"name": name, "source": src, "structure": conv.as_dict(),
                    "lattice": np.asarray(conv.lattice.matrix, dtype=np.float64),
                    "formula": conv.composition.reduced_formula, "natoms": len(conv),
                    "crystal_system": sga.get_crystal_system(), "space_group_number": sga.get_space_group_number()})
    return out


def _lattice_catalog() -> list[dict]:
    return [{"name": n, "source": "lattice_only_fixture", "structure": None,
             "lattice": lattice_from_parameters(*p), "formula": "", "natoms": 0, "crystal_system": cs,
             "space_group_number": np.nan} for n, cs, p in LATTICE_PROTOTYPES]


# --------------------------------------------------------------------------------------------- config
@dataclass
class SyntheticConfig:
    name: str = "synthetic_dev"
    provenance: str = "synthetic_dev"
    lattice_only: bool = False
    n_structures: int | None = None  # None = whole catalog (40 pymatgen / 9 lattice-only)
    structures: list | None = None  # optional subset of catalog names
    n_per_structure: int = 41  # including the exact zero-strain sample
    grids: dict = field(default_factory=lambda: {"r10-80_s0.02": {"start": 10.0, "step": 0.02, "n": 3500}})
    dtype: str = "float32"
    seed: int = 0
    split_fractions: tuple = (0.6, 0.2, 0.2)
    workers: int = 1
    max_rms: float = 0.01
    small_fraction: float = 0.5
    small_max: float = 0.002
    modes: tuple = ("hydrostatic", "uniaxial", "anisotropic")
    include_zero: bool = True
    wavelength: float = CU_KA_PYMATGEN
    profile: dict = field(default_factory=dict)  # ProfileConfig fields

    def __post_init__(self) -> None:
        self.split_fractions = tuple(float(f) for f in self.split_fractions)
        self.modes = tuple(self.modes)
        if len(self.split_fractions) != 3 or abs(sum(self.split_fractions) - 1.0) > 1e-6:
            raise ValueError(f"split_fractions must be 3 values summing to 1, got {self.split_fractions}")
        if str(self.provenance).lower().startswith("production"):
            raise ValueError("Synthetic data must never carry a 'production' provenance")
        if self.n_per_structure < 1 + int(self.include_zero):
            raise ValueError("n_per_structure too small")
        if not self.grids:
            raise ValueError("At least one grid is required")
        unknown = set(self.modes) - {"hydrostatic", "uniaxial", "anisotropic"}
        if unknown:
            raise ValueError(f"Unknown deformation modes {sorted(unknown)}")

    def grid_objects(self) -> dict[str, AngularGrid]:
        return {k: AngularGrid(float(v["start"]), float(v["step"]), int(v["n"])) for k, v in self.grids.items()}

    def profile_config(self) -> ProfileConfig:
        return ProfileConfig(**{"wavelength": self.wavelength, **(self.profile or {})})


# --------------------------------------------------------------------------------------------- sampling
def sample_axis_strains(rng: np.random.Generator, n: int, cfg: SyntheticConfig) -> tuple[np.ndarray, list[str]]:
    """(n, 3) axis strains and mode names; row 0 is exact zero when cfg.include_zero."""
    e = np.zeros((n, 3))
    modes = []
    for i in range(n):
        if i == 0 and cfg.include_zero:
            modes.append("zero")
            continue
        small = rng.random() < cfg.small_fraction
        r = rng.uniform(1e-5, cfg.small_max) if small else rng.uniform(cfg.small_max, cfg.max_rms)
        mode = cfg.modes[int(rng.integers(len(cfg.modes)))]
        if mode == "hydrostatic":
            v = np.full(3, rng.choice([-1.0, 1.0]))
        elif mode == "uniaxial":
            v = np.zeros(3)
            v[int(rng.integers(3))] = rng.choice([-1.0, 1.0]) * np.sqrt(3.0)
        else:
            v = rng.normal(size=3)
            v = v / np.sqrt(np.mean(v**2))
        e[i] = r * v  # RMS of e[i] == r
        modes.append(mode)
    return e, modes


def assign_splits(crystal_systems: list[str], fractions, seed: int) -> list[str]:
    """Structure-level split stratified by crystal system (largest-deficit assignment, deterministic)."""
    rng = np.random.default_rng(seed)
    n = len(crystal_systems)
    order = sorted(range(n), key=lambda i: (crystal_systems[i], rng.random()))
    names = ("train", "val", "test")
    f = np.asarray(fractions, dtype=np.float64)
    counts = np.zeros(3)
    out = [""] * n
    for k, i in enumerate(order):
        deficit = f * (k + 1) - counts
        j = int(np.argmax(deficit))
        out[i] = names[j]
        counts[j] += 1
    return out


def _simulate_structure(args) -> dict:
    """Peak lists of the reference and every perturbation, rendered onto all grids (one structure)."""
    entry, s_idx, cfg_d = args
    cfg = SyntheticConfig(**cfg_d)
    rng = np.random.default_rng([cfg.seed, s_idx])
    grids = cfg.grid_objects()
    prof = cfg.profile_config()
    lo = max(0.5, min(g.start for g in grids.values()) - 2.0)
    hi = min(179.0, max(g.stop for g in grids.values()) + 2.0)
    L0 = entry["lattice"]
    e, modes = sample_axis_strains(rng, cfg.n_per_structure, cfg)
    L1 = apply_axis_strain(np.broadcast_to(L0, (len(e), 3, 3)), e)
    if cfg.lattice_only:
        def peaks(L):
            return lattice_only_peaks(L, cfg.wavelength, (lo, hi))
    else:
        from pymatgen.analysis.diffraction.xrd import XRDCalculator
        from pymatgen.core import Lattice, Structure

        calc = XRDCalculator(wavelength=cfg.wavelength)
        base = Structure.from_dict(entry["structure"])

        def peaks(L):
            s = Structure(Lattice(L), base.species, base.frac_coords)
            return pymatgen_peaks(s, cfg.wavelength, (lo, hi), calc)

    ref = peaks(L0)
    pert_peaks = [ref if (m == "zero") else peaks(L1[i]) for i, m in enumerate(modes)]
    out = {"ideal": {}, "perturbed": {}}
    for gname, g in grids.items():
        x = g.values
        clean = dict(prof.to_dict(), noise_std=0.0)
        out["ideal"][gname] = render_pattern(*ref, x, ProfileConfig(**clean))
        nrng = np.random.default_rng([cfg.seed, s_idx, 7])
        out["perturbed"][gname] = np.stack([render_pattern(*p, x, prof, nrng) for p in pert_peaks])
    out["L0"], out["L1"], out["modes"] = np.broadcast_to(L0, (len(e), 3, 3)).copy(), L1, modes
    return out


# --------------------------------------------------------------------------------------------- generate
def generate(cfg: SyntheticConfig, out_dir: str | Path) -> dict[str, Path]:
    """Generate one dataset directory per grid under ``out_dir``; returns {grid_name: path}."""
    out_dir = Path(out_dir)
    catalog = _lattice_catalog() if cfg.lattice_only else _structure_catalog()
    if cfg.structures:
        names = set(cfg.structures)
        catalog = [c for c in catalog if c["name"] in names]
        missing = names - {c["name"] for c in catalog}
        if missing:
            raise ValueError(f"Unknown structures {sorted(missing)}")
    if cfg.n_structures is not None:
        catalog = catalog[: int(cfg.n_structures)]
    S, P = len(catalog), cfg.n_per_structure
    splits = assign_splits([c["crystal_system"] for c in catalog], cfg.split_fractions, cfg.seed)
    cfg_d = asdict(cfg)
    jobs = [(c, i, cfg_d) for i, c in enumerate(catalog)]
    if cfg.workers and cfg.workers > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(int(cfg.workers)) as pool:
            results = pool.map(_simulate_structure, jobs)
    else:
        results = [_simulate_structure(j) for j in jobs]

    st_rows, sa_rows = [], []
    L0 = np.concatenate([r["L0"] for r in results])
    L1 = np.concatenate([r["L1"] for r in results])
    labels = strain_labels(L0, L1)
    for i, (c, r) in enumerate(zip(catalog, results)):
        st_rows.append({"structure_index": i, "ideal_xrd_row": i, "sample_start_row": i * P,
                        "sample_stop_row_exclusive": (i + 1) * P, "name": c["name"], "source": c["source"],
                        "formula": c["formula"], "natoms": c["natoms"], "crystal_system": c["crystal_system"],
                        "space_group_number": c["space_group_number"], "split": splits[i]})
        for k, m in enumerate(r["modes"]):
            sa_rows.append({"xrd_row": i * P + k, "structure_index": i, "sample_in_structure": k, "split": splits[i],
                            "crystal_system": c["crystal_system"], "deformation_mode": m})
    samples = pd.DataFrame(sa_rows)
    for k, v in labels.items():
        samples[k] = np.where(np.abs(v) < 1e-15, 0.0, v)
    samples.insert(6, "rms_group", rms_band(samples["strain_rms"].to_numpy()))
    structures = pd.DataFrame(st_rows)

    dirs = {}
    for gname, g in cfg.grid_objects().items():
        d = out_dir / gname
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "ideal_xrd.npy", np.stack([r["ideal"][gname] for r in results]).astype(cfg.dtype))
        np.save(d / "perturbed_xrd.npy", np.concatenate([r["perturbed"][gname] for r in results]).astype(cfg.dtype))
        np.save(d / "lattice_before.npy", L0)
        np.save(d / "lattice_after.npy", L1)
        structures.to_csv(d / "structures.csv", index=False)
        samples.to_csv(d / "samples.csv", index=False)
        atomic_write_json(d / "dataset_manifest.json", {
            "schema": "simxrd-paired/1", "name": cfg.name, "provenance": cfg.provenance, "grid_name": gname,
            "grid": g.to_dict(), "wavelength": cfg.wavelength, "profile": cfg.profile_config().to_dict(),
            "lattice_only": cfg.lattice_only, "intensities_physical": not cfg.lattice_only,
            "n_structures": S, "n_samples": S * P, "n_per_structure": P, "dtype": cfg.dtype,
            "strain_label": "lattice_axis_length_rms", "generator": "simxrd_ml.data.synthetic", "config": cfg_d,
            "structures_per_split": structures["split"].value_counts().to_dict(),
        })
        dirs[gname] = d
    return dirs

#!/usr/bin/env python
"""Generate a **surrogate** of Production DB v1 with a pysimxrd-equivalent simulator.

Identical to Production DB v1: the 1000 Materials Project structures (fetched and verified by
``scripts/fetch_mp_structures.py``), the per-sample strain plan (``strain_a/b/c`` exactly as in ``samples.csv``),
the structure-level splits (800/100/100), the 3500-point 10–79.98° grid, float64 storage, max-100 scaling.
Not identical (unknown): Production's simulator configuration and random streams, and how its ideal channel
was rendered. See ``simxrd_ml.simulation.pysimxrd_profile`` and ``docs/SURROGATE_V1.md``.
**Numbers obtained on this dataset are surrogate results and must never be reported as Production results.**

  python scripts/generate_surrogate_v1.py --metadata references/production_db_v1_metadata \
      --structures data/production_v1_structures/structures.json.gz --out data/surrogate_v1 --workers 18

Resumable: one ``chunks/structure_XXXX.npz`` per structure; rerun to continue, then the merge step writes
``ideal_xrd.npy``, ``perturbed_xrd.npy``, ``lattice_before.npy``, ``lattice_after.npy``, CSVs and
``dataset_manifest.json``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simxrd_ml.simulation.pysimxrd_profile import (  # noqa: E402
    GRID,
    WAVELENGTH_CUKA,
    PysimxrdParams,
    conventional_cell,
    ideal_pattern,
    perturbed_pattern,
    stick_pattern,
    strain_lattice,
)
from simxrd_ml.utils.io import atomic_write_json, sha256_file  # noqa: E402

_STATE: dict = {}


# WPEM d-spacing formula per pysimxrd crystal-system code, and which strained axes it can see
WPEM_SYSTEMS = {1: "cubic(a)", 2: "hexagonal(a,c)", 3: "tetragonal(a,c)", 4: "orthorhombic(a,b,c)",
                5: "rhombohedral(a,alpha)", 6: "monoclinic(a,b,c,beta)", 7: "triclinic(all)"}


def _init(structs: dict, samples: pd.DataFrame, params: dict, chunk_dir: str, simulator: str) -> None:
    _STATE.update(structs=structs, samples=samples, params=PysimxrdParams(**params), chunk_dir=Path(chunk_dir),
                  simulator=simulator)


def _wpem_setup(st):
    """pysimxrd generator.parser(sim_model='WPEM') preamble on the undeformed conventional cell."""
    from pymatgen.io.ase import AseAtomsAdaptor
    from Pysimxrd import generator as gen
    from Pysimxrd.utils import WPEMsim, funs

    atoms = AseAtomsAdaptor.get_atoms(st)
    lc, _, c_atom = funs.prim2conv(atoms, False)
    sgn, symbol = gen._spacegroup_from_atoms(c_atom)
    return {"lc": np.asarray(lc, dtype=np.float64), "vol": c_atom.get_volume(), "sgn": sgn, "symbol": symbol,
            "system": WPEMsim.space_group_to_crystal_system(sgn),
            "coords": WPEMsim.c_atom_covert2WPEMformat(c_atom.get_scaled_positions(), c_atom.get_chemical_symbols())}


def _wpem_pattern(w: dict, strain, p: PysimxrdParams, seed: int) -> np.ndarray:
    """pysimxrd 1.0.0 WPEMsim.pxrdsim with the deformed lattice constants (pure axis stretch: lengths scaled,
    angles unchanged, exactly as prim2conv(deformation=True) with lattice_torsion_ratio=0). Volume, symmetry
    and atoms come from the undeformed conventional cell, as in parser(). The global numpy RNG is seeded per
    sample because pysimxrd draws its orientation factors from it."""
    from Pysimxrd.utils import WPEMsim

    latt = list(w["lc"])
    for i in range(3):
        latt[i] = w["lc"][i] * (1.0 + float(strain[i]))
    np.random.seed(seed % (2**32))
    _, y = WPEMsim.pxrdsim(w["vol"], w["symbol"], w["coords"], latt, w["system"], p.grainsize, list(p.orientation),
                           p.thermo_vibration, p.zero_shift, p.dis_detector2sample / 10, p.half_height_slit_detector,
                           p.half_height_sample, 6, p.background_ratio, p.mixture_noise_ratio, "reciprocal")
    return np.asarray(y, dtype=np.float64)


def _one(si: int) -> tuple[int, float]:
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.core import Structure

    f = _STATE["chunk_dir"] / f"structure_{si:04d}.npz"
    if f.exists():
        return si, 0.0
    t0 = time.time()
    calc = XRDCalculator()
    st = Structure.from_dict(_STATE["structs"][str(si)])
    lat, pos, num = conventional_cell(st)
    mu0, I0 = stick_pattern(lat, pos, num, calculator=calc)
    ideal = ideal_pattern(mu0, I0)
    rows = _STATE["samples"].loc[_STATE["samples"]["structure_index"] == si].sort_values("xrd_row")
    def run(use_wpem: bool):
        pert, la, lb, npk = [], [], [], []
        for r in rows.itertuples():
            e = (r.strain_a, r.strain_b, r.strain_c)
            L1 = strain_lattice(lat, e)
            if not use_wpem:
                mu, inten = stick_pattern(L1, pos, num, calculator=calc)
                pert.append(perturbed_pattern(mu, inten, _STATE["params"], np.random.default_rng(int(r.random_seed))))
                npk.append(len(mu))
            else:
                with np.errstate(all="ignore"):
                    y = _wpem_pattern(wpem, e, _STATE["params"], int(r.random_seed))
                if y.shape != GRID.shape or not np.isfinite(y).all() or y.max() <= 0:
                    raise ValueError(f"WPEM pattern invalid (shape {y.shape}, finite {np.isfinite(y).all()})")
                pert.append(y)
                npk.append(-1)
            lb.append(lat)
            la.append(L1)
        return pert, la, lb, npk

    wpem, fallback = None, ""
    if _STATE["simulator"] == "wpem":
        try:
            wpem = _wpem_setup(st)
            pert, la, lb, npk = run(True)
        except Exception as exc:  # noqa: BLE001  (recorded per structure; the structure uses the matgen path)
            fallback = f"{type(exc).__name__}: {exc}"[:300]
            wpem = None
    if wpem is None:
        pert, la, lb, npk = run(False)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, ideal=ideal, perturbed=np.stack(pert), xrd_row=rows["xrd_row"].to_numpy(),
             lattice_before=np.stack(lb), lattice_after=np.stack(la), n_peaks=np.array(npk),
             n_conv_sites=len(num), wpem_system=-1 if wpem is None else wpem["system"],
             wpem_spacegroup=-1 if wpem is None else wpem["sgn"],
             perturbed_finite=bool(np.isfinite(np.stack(pert)).all()), wpem_fallback=fallback)
    tmp.replace(f)
    return si, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True, help="dir with structures.csv and samples.csv (Production DB v1)")
    ap.add_argument("--structures", required=True, help="structures.json.gz from fetch_mp_structures.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N structures (timing / smoke)")
    ap.add_argument("--simulator", choices=["wpem", "matgen"], default="wpem",
                    help="perturbed-pattern path of pysimxrd. 'wpem' (default) fits the real Production demo "
                         "patterns best (outputs/surrogate_v1/calibration_*.json)")
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    meta = Path(args.metadata)
    st = pd.read_csv(meta / "structures.csv")
    sm = pd.read_csv(meta / "samples.csv")
    with gzip.open(args.structures, "rt") as fh:
        structs = json.load(fh)
    missing = [int(s) for s in st["structure_index"] if str(int(s)) not in structs]
    if missing:
        raise SystemExit(f"{len(missing)} structures lack a verified MP structure (e.g. {missing[:5]}); "
                         "the surrogate requires all of them to keep the v1 layout")
    out = Path(args.out)
    chunks = out / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    # zero_shift: WPEM's default is 0.1 deg; the real Production patterns fit 0.0 (MSE 0.91 vs 13.5)
    params = PysimxrdParams(zero_shift=0.0)
    todo = st["structure_index"].astype(int).tolist()[: args.limit]
    # largest cells first for better load balance
    todo.sort(key=lambda s: -int(st.loc[st.structure_index == s, "natoms"].iloc[0]))
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(structs, sm, params.to_dict(), str(chunks), args.simulator)) as pool:
        for k, (si, dt) in enumerate(pool.imap_unordered(_one, todo)):
            if k % 25 == 0 or k == len(todo) - 1:
                print(f"  {k + 1}/{len(todo)} structure {si} {dt:.1f}s elapsed {time.time() - t0:.0f}s", flush=True)
    if args.no_merge or args.limit:
        return

    n_bins = len(GRID)
    ideal = np.lib.format.open_memmap(out / "ideal_xrd.npy", "w+", np.float64, (len(st), n_bins))
    pert = np.lib.format.open_memmap(out / "perturbed_xrd.npy", "w+", np.float64, (len(sm), n_bins))
    lb = np.lib.format.open_memmap(out / "lattice_before.npy", "w+", np.float64, (len(sm), 3, 3))
    la = np.lib.format.open_memmap(out / "lattice_after.npy", "w+", np.float64, (len(sm), 3, 3))
    npk = np.zeros(len(sm), dtype=np.int64)
    wsys, wsg, finite, fb = {}, {}, {}, {}
    for r in st.itertuples():
        z = np.load(chunks / f"structure_{int(r.structure_index):04d}.npz")
        ideal[int(r.ideal_xrd_row)] = z["ideal"]
        rows = z["xrd_row"]
        pert[rows], lb[rows], la[rows], npk[rows] = z["perturbed"], z["lattice_before"], z["lattice_after"], z["n_peaks"]
        si = int(r.structure_index)
        wsys[si], wsg[si], finite[si] = int(z["wpem_system"]), int(z["wpem_spacegroup"]), bool(z["perturbed_finite"])
        fb[si] = str(z["wpem_fallback"]) if "wpem_fallback" in z else ""
    for a in (ideal, pert, lb, la):
        a.flush()
    del ideal, pert, lb, la
    st2 = st.copy()
    if args.simulator == "wpem":
        st2["wpem_system"] = st2["structure_index"].map(wsys)
        st2["wpem_d_formula"] = st2["wpem_system"].map(WPEM_SYSTEMS)
        st2["wpem_spacegroup"] = st2["structure_index"].map(wsg)
        st2["perturbed_simulator"] = np.where(st2["structure_index"].map(fb).astype(bool), "matgen_fallback", "wpem")
        st2["wpem_fallback_reason"] = st2["structure_index"].map(fb)
        print(f"WPEM fallbacks (matgen path used): {int((st2.perturbed_simulator != 'wpem').sum())} structures")
    st2.to_csv(out / "structures.csv", index=False)
    if not all(finite.values()):
        print(f"WARNING: non-finite perturbed patterns in structures {[k for k, v in finite.items() if not v]}")
    sm2 = sm.copy()
    sm2["n_sticks_perturbed"] = npk
    sm2.to_csv(out / "samples.csv", index=False)
    atomic_write_json(out / "dataset_manifest.json", {
        "schema": "simxrd-paired/1",
        "name": f"surrogate_production_v1_{args.simulator}",
        "provenance": "surrogate",
        "warning": "SURROGATE of Production DB v1 (same structures, strain plan and splits; pysimxrd-equivalent "
                   "simulator with default parameters). Not Production data.",
        "grid": {"start": 10.0, "step": 0.02, "n": n_bins},
        "wavelength": WAVELENGTH_CUKA,
        "profile": {"perturbed": {"simulator": "pysimxrd-1.0.0 WPEMsim.pxrdsim (reference code, unmodified)"
                                  if args.simulator == "wpem" else
                                  "pysimxrd-1.0.0 matgen_pxrdsim (exact re-implementation)", **params.to_dict()},
                    "ideal": "pymatgen XRDCalculator sticks, nearest 0.02-degree bin, max 100 (hypothesis)"},
        "strain_application": "conventional cell (spglib standardize_cell, no_idealize); lattice vector i scaled by 1+strain_i",
        "label_source": "strain_a/b/c and strain_rms copied from Production DB v1 samples.csv (exact)",
        "structures_source": json.loads((Path(args.structures).parent / "report.json").read_text())["source"],
        "metadata_sha256": {f: sha256_file(meta / f) for f in ("structures.csv", "samples.csv")},
        "dtype": "float64",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
    })
    print(f"merged into {out}")


if __name__ == "__main__":
    main()

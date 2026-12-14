#!/usr/bin/env python
"""Crystal pool for simulated Production-DB-v2-like training data, from the cached public Materials Project release.

Every structure is brought into the generator's cell setting (``spglib.standardize_cell(to_primitive=False,
no_idealize=True)``) and reduced to its reflection table (``v2_crystal.crystal_factors``). Excluded, to keep evaluation
structure-disjoint: every material whose id *or reduced formula* occurs in the validation or test split of the v2 subset or
of Production DB v1. Sampling over (crystal system, atom-count bin) strata is proportional to sqrt(stratum size), like the
subset's own selection.

  python scripts/build_v2_structure_pool.py --n 40000 --out data/v2_sim_pool
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simxrd_ml.physics.reflections import laue_rotations_of_cell  # noqa: E402
from simxrd_ml.simulation.v2_crystal import crystal_factors  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json  # noqa: E402

BINS = (4, 12, 32, 80)


def index_shard(f: str) -> list[tuple]:
    out = []
    with gzip.open(f, "rt") as fh:
        for k, line in enumerate(fh):
            d = json.loads(line)
            sym = d.get("symmetry") or {}
            out.append((f, k, d["material_id"], d["formula_pretty"], int(d["nsites"]), sym.get("crystal_system"),
                        float(d["volume"]), bool(d.get("deprecated"))))
    return out


def metric_change(R: np.ndarray, G0: np.ndarray) -> np.ndarray:
    return np.abs(np.einsum("mji,jk,mkl->mil", R, G0, R) - G0).max((1, 2)) / np.abs(G0).max()


def process(job) -> list[dict]:
    import spglib
    from pymatgen.core import Element

    f, lines, max_refl, max_atoms = job
    out = []
    want = dict(lines)
    with gzip.open(f, "rt") as fh:
        for k, line in enumerate(fh):
            if k not in want:
                continue
            d = json.loads(line)
            s = d["structure"]
            try:
                lat = np.asarray(s["lattice"]["matrix"], float)
                frac = np.asarray([x["abc"] for x in s["sites"]], float)
                num = np.asarray([Element(x["species"][0]["element"].split("+")[0]).Z for x in s["sites"]], int)
                if any(len(x["species"]) != 1 or abs(x["species"][0]["occu"] - 1) > 1e-6 for x in s["sites"]):
                    continue
                cell = spglib.standardize_cell((lat, frac, num), to_primitive=False, no_idealize=True)
                if cell is None or len(cell[2]) > max_atoms or len(np.unique(cell[2])) > 8:
                    continue
                cf = crystal_factors(*cell, max_reflections=max_refl)
                if len(cf.hkl) < 4:
                    continue
                R = laue_rotations_of_cell(*cell)
                G0 = cf.lattice @ cf.lattice.T
                if len(R) > 24 or metric_change(R, G0).max() > 5e-3:
                    continue
                R2 = laue_rotations_of_cell(*cell, symprec=0.1)  # near-symmetry: axes a pattern cannot tell apart
                R2 = R2[metric_change(R2, G0) < 0.02]
                if not len(R) <= len(R2) <= 24:
                    R2 = R
            except Exception:  # noqa: BLE001  (missing scattering factors, spglib failures: skipped and counted)
                continue
            out.append({"key": want[k], "cf": cf, "rots": R, "rots_loose": R2})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--cache", default="downloads/mp_s3/2023-11-01")
    ap.add_argument("--v2-root", default="data/production_v2_subset/Production_v2_Representative_Subset")
    ap.add_argument("--v2-split", default="configs/data/production_v2_subset_split.csv")
    ap.add_argument("--v1-structures", default="references/production_db_v1_metadata/structures.csv")
    ap.add_argument("--max-reflections", type=int, default=4000)
    ap.add_argument("--max-atoms", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default="data/v2_sim_pool")
    args = ap.parse_args()
    from pymatgen.core import Composition

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    idx_file = out / "mp_index.csv"
    t0 = time.time()
    with Pool(args.jobs) as pool:
        if not idx_file.exists():
            rows = [r for rs in pool.imap_unordered(index_shard, sorted(glob.glob(f"{args.cache}/*/*.jsonl.gz"))) for r in rs]
            pd.DataFrame(rows, columns=["shard", "line", "mp_id", "formula", "nsites", "system", "volume",
                                        "deprecated"]).to_csv(idx_file, index=False)
        ix = pd.read_csv(idx_file, keep_default_na=False)
        red = lambda f: Composition(f).reduced_formula  # noqa: E731
        st = pd.read_csv(Path(args.v2_root) / "metadata" / "structures.csv").merge(
            pd.read_csv(args.v2_split)[["structure_id", "split"]], on="structure_id", suffixes=("_", ""))
        v1 = pd.read_csv(args.v1_structures)
        held = pd.concat([st.loc[st["split"] != "train", ["mp_id", "formula"]], v1.loc[v1["split"] != "train", ["mp_id", "formula"]]])
        ban_id, ban_f = set(held["mp_id"]), {red(f) for f in held["formula"]}
        ix = ix[(~ix["deprecated"].astype(str).eq("True")) & (ix["nsites"] <= args.max_atoms)].drop_duplicates("mp_id")
        n_all = len(ix)
        ix = ix[~ix["mp_id"].isin(ban_id)]
        ix = ix[~ix["formula"].map(red).isin(ban_f)]
        n_ok = len(ix)
        ix["stratum"] = ix["system"] + "_" + np.digitize(ix["nsites"], BINS).astype(str)
        size = ix["stratum"].value_counts()
        w = (ix["stratum"].map(size) ** -0.5).to_numpy()
        rng = np.random.default_rng(args.seed)
        pick = ix.iloc[rng.choice(len(ix), size=min(args.n, len(ix)), replace=False, p=w / w.sum())]
        jobs = [(f, [(int(a), b) for a, b in zip(g["line"], g["mp_id"])], args.max_reflections, args.max_atoms)
                for f, g in pick.groupby("shard")]
        jobs = [(f, li[i:i + 100], a, b) for f, li, a, b in jobs for i in range(0, len(li), 100)]
        res = [r for rs in pool.imap_unordered(process, jobs) for r in rs]
    res.sort(key=lambda r: r["key"])
    E = max(r["cf"].G.shape[1] for r in res)
    n = np.array([len(r["cf"].hkl) for r in res])
    G = np.zeros((n.sum(), E), np.complex64)
    Z, ab = np.zeros((len(res), E), np.float32), np.zeros((len(res), E, 4, 2), np.float32)
    rots, nr = ({k: np.zeros((len(res), 24, 3, 3), np.int8) for k in ("rots", "rots_loose")},
                {k: np.zeros(len(res), np.int64) for k in ("rots", "rots_loose")})
    o = 0
    for i, r in enumerate(res):
        c = r["cf"]
        e = c.G.shape[1]
        G[o:o + n[i], :e] = c.G
        Z[i, :e], ab[i, :e] = c.Z, c.ab
        for k in rots:
            rots[k][i], nr[k][i] = r[k][0], len(r[k])
            rots[k][i, :nr[k][i]] = r[k]
        o += n[i]
    np.savez(out / "pool.npz", count=n, hkl=np.concatenate([r["cf"].hkl for r in res]), G=G, Z=Z, ab=ab,
             lattice=np.stack([r["cf"].lattice for r in res]), rots=rots["rots"], n_rots=nr["rots"],
             rots_loose=rots["rots_loose"], n_rots_loose=nr["rots_loose"])
    man = ix.set_index("mp_id").loc[[r["key"] for r in res], ["formula", "nsites", "system"]].reset_index()
    man["n_reflections"] = n
    man.to_csv(out / "pool.csv", index=False)
    rep = {"source": args.cache, "n_indexed": n_all, "n_after_exclusion": n_ok, "n_banned_formulas": len(ban_f),
           "requested": args.n, "kept": len(res), "systems": man["system"].value_counts().to_dict(),
           "reflections_percentiles": dict(zip(["p10", "p50", "p90", "p99"], np.percentile(n, [10, 50, 90, 99]).tolist())),
           "near_symmetric_crystals": int((nr["rots_loose"] > nr["rots"]).sum()),
           "max_reflections": args.max_reflections, "seed": args.seed, "seconds": round(time.time() - t0)}
    atomic_write_json(out / "report.json", rep)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

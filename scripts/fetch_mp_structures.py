#!/usr/bin/env python
"""Fetch the crystal structures of a dataset's ``mp_id``s from the public Materials Project AWS Open Data bucket.

No API key is needed. Only the summary shards that can contain the requested structures are downloaded
(``collections/<release>/summary/nelements=<n>/symmetry_number=<sg>.jsonl.gz``); a structure whose MP space
group differs from ``structures.csv`` is looked up in the other shards of the same element count.

Every structure is **verified** against the dataset metadata: number of sites (``natoms``) must match exactly
and the cell volume must agree with ``volume_A3`` to ``--vol-rtol``. Unverified structures are reported and
left out; nothing is guessed.

  python scripts/fetch_mp_structures.py --structures references/production_db_v1_metadata/structures.csv \
      --out data/production_v1_structures

Outputs: ``<out>/structures.json.gz`` (``{structure_index: pymatgen Structure dict}``), ``<out>/report.json``.
Shards are cached in ``downloads/mp_s3/<release>/`` (gitignored).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import pandas as pd  # noqa: E402

BUCKET = "https://materialsproject-build.s3.amazonaws.com"
ROOT = Path(__file__).resolve().parents[1]


def shard(release: str, nel: int, sg: int, cache: Path) -> Path:
    f = cache / release / f"nelements={nel}" / f"symmetry_number={sg}.jsonl.gz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BUCKET}/collections/{release}/summary/nelements={nel}/symmetry_number={sg}.jsonl.gz"
        tmp = f.with_suffix(".part")
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(url, tmp)
                break
            except Exception as e:  # noqa: BLE001
                if getattr(e, "code", None) == 404:
                    return f  # shard does not exist: no material of this kind
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"download failed: {url}")
        tmp.replace(f)
    return f


def scan(f: Path, wanted: set[str]) -> dict[str, dict]:
    out = {}
    if not f.exists():
        return out
    with gzip.open(f, "rt") as fh:
        for line in fh:
            if not any(w in line for w in wanted):
                continue
            d = json.loads(line)
            if d.get("material_id") in wanted:
                out[d["material_id"]] = {"structure": d["structure"], "nsites": d["nsites"], "volume": d["volume"],
                                         "formula_pretty": d.get("formula_pretty"),
                                         "mp_spacegroup": (d.get("symmetry") or {}).get("number"),
                                         "deprecated": d.get("deprecated")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structures", required=True, help="structures.csv with mp_id, n_elements, space_group_number, natoms, volume_A3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--release", nargs="+", default=["2023-11-01", "2022-10-28"],
                    help="MP releases tried in order; a structure is taken from the first release that verifies it")
    ap.add_argument("--vol-rtol", type=float, default=1e-6)
    ap.add_argument("--cache", default=str(ROOT / "downloads" / "mp_s3"))
    args = ap.parse_args()

    st = pd.read_csv(args.structures)
    cache = Path(args.cache)
    verified: dict[str, tuple[str, dict]] = {}
    found: dict[str, dict] = {}
    for release in args.release:
        need = st[~st["mp_id"].isin(verified)]
        if need.empty:
            break
        rel_found: dict[str, dict] = {}
        for (nel, sg), g in need.groupby(["n_elements", "space_group_number"]):
            rel_found.update(scan(shard(release, int(nel), int(sg), cache), set(g["mp_id"])))
        missing = set(need["mp_id"]) - set(rel_found)
        if missing:  # MP space group may differ from the dataset's spglib(symprec) value: scan other shards
            for nel in sorted(need.loc[need["mp_id"].isin(missing), "n_elements"].unique()):
                for sg in range(1, 231):
                    left = missing - set(rel_found)
                    if not left:
                        break
                    rel_found.update(scan(shard(release, int(nel), sg, cache), left))
        for r in need.itertuples():
            d = rel_found.get(r.mp_id)
            if d is None:
                continue
            d = {**d, "release": release}
            found.setdefault(r.mp_id, d)
            if d["nsites"] == int(r.natoms) and abs(d["volume"] - r.volume_A3) / r.volume_A3 <= args.vol_rtol:
                verified[r.mp_id] = (release, d)
                found[r.mp_id] = d

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    structs, rows = {}, []
    for r in st.itertuples():
        d = found.get(r.mp_id)
        rec = {"structure_index": int(r.structure_index), "mp_id": r.mp_id, "found": d is not None,
               "release": None if d is None else d["release"]}
        if d is not None:
            rel = abs(d["volume"] - r.volume_A3) / r.volume_A3
            rec.update(nsites=d["nsites"], natoms=int(r.natoms), vol_rel_diff=rel, mp_spacegroup=d["mp_spacegroup"],
                       dataset_spacegroup=int(r.space_group_number), deprecated=d["deprecated"])
            rec["verified"] = bool(d["nsites"] == int(r.natoms) and rel <= args.vol_rtol)
            if rec["verified"]:
                structs[str(int(r.structure_index))] = d["structure"]
        else:
            rec["verified"] = False
        rows.append(rec)
    rep = pd.DataFrame(rows)
    with gzip.open(out_dir / "structures.json.gz", "wt") as fh:
        json.dump(structs, fh)
    summary = {"releases_tried": args.release, "source": f"{BUCKET}/collections/<release>/summary",
               "n_by_release": rep.loc[rep["verified"], "release"].value_counts().to_dict(),
               "n_requested": len(st), "n_found": int(rep["found"].sum()), "n_verified": int(rep["verified"].sum()),
               "max_vol_rel_diff_verified": float(rep.loc[rep["verified"], "vol_rel_diff"].max()) if rep["verified"].any() else None,
               "spacegroup_mismatch_mp_vs_dataset": int((rep["mp_spacegroup"] != rep["dataset_spacegroup"]).sum())
               if "mp_spacegroup" in rep else None,
               "unverified": rep.loc[~rep["verified"]].to_dict("records")}
    (out_dir / "report.json").write_text(json.dumps(summary, indent=1, default=str))
    rep.to_csv(out_dir / "report.csv", index=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "unverified"}, indent=1))
    print(f"unverified: {len(summary['unverified'])}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Validate a paired XRD dataset and run leakage audits (read-only; never modifies the data).

  python scripts/validate_dataset.py --root /data/SimXRD_dataset_v1 --profile production_v1
  python scripts/validate_dataset.py --root /data/simxrd               # parent containing merged/ also works
  python scripts/validate_dataset.py --root data/grid_study/r10-80_s0.02 --quick
  python scripts/validate_dataset.py --metadata-only references/production_db_v1_metadata   # CSV-only audit

Checks: file presence, shapes/dtypes, finite values (chunked scan), split agreement and structure-level
disjointness, structure → ideal-row mapping, labels recomputed from lattice matrices, exact/near duplicate
reference patterns across splits, and overlap with the upstream MP-20 / MP-full pretraining splits (which
structures the pretrained checkpoints were fitted on). Writes a JSON report (default outputs/validation/).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import pandas as pd  # noqa: E402

from simxrd_ml.backbones.upstream import upstream_dir  # noqa: E402
from simxrd_ml.data.paired import normalize_split  # noqa: E402
from simxrd_ml.data.validation import PRODUCTION_V1_EXPECTED, pretraining_overlap, validate_dataset  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json, project_root  # noqa: E402

PROFILES = {"production_v1": PRODUCTION_V1_EXPECTED, "none": None}


def overlap_report(structures: pd.DataFrame, splits_dir: Path) -> dict:
    ov = pretraining_overlap(structures, splits_dir)
    ov["split"] = ov["split"].map(normalize_split)
    rep = {"splits_dir": str(splits_dir)}
    for fam in ("mp20", "mpfull"):
        tab = pd.crosstab(ov["split"], ov[f"{fam}_split"])
        rep[fam] = {str(k): {str(c): int(v) for c, v in row.items()} for k, row in tab.iterrows()}
    rep["test_structures_seen_in_mpfull_train"] = int(((ov["split"] == "test") & (ov["mpfull_split"] == "train")).sum())
    rep["test_structures_seen_in_mp20_train"] = int(((ov["split"] == "test") & (ov["mp20_split"] == "train")).sum())
    rep["per_structure"] = ov.to_dict(orient="list")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="dataset directory (files directly inside, or a parent with merged/)")
    ap.add_argument("--metadata-only", default=None, help="directory with structures.csv only (no arrays)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="none")
    ap.add_argument("--quick", action="store_true", help="skip finite scan, label recompute and duplicate audit")
    ap.add_argument("--hash", action="store_true", help="SHA256 every file (slow for 580 GB)")
    ap.add_argument("--splits-dir", default=None, help="upstream split id lists (default: pinned upstream clone)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.root and not args.metadata_only:
        ap.error("--root or --metadata-only is required")

    splits_dir = Path(args.splits_dir) if args.splits_dir else upstream_dir() / "training" / "splits"
    if args.metadata_only:
        st = pd.read_csv(Path(args.metadata_only) / "structures.csv")
        rep = {"root": args.metadata_only, "metadata_only": True}
    else:
        rep = validate_dataset(args.root, PROFILES[args.profile], scan_arrays=not args.quick,
                               recompute_labels=not args.quick, hash_files=args.hash, duplicate_check=not args.quick)
        from simxrd_ml.data.paired import PairedXRDData

        st = PairedXRDData(args.root).structures
        for name, c in rep["checks"].items():
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] {name}: {c.get('detail', '')}")
    if "mp_id" in st.columns and splits_dir.exists():
        rep["pretraining_overlap"] = overlap_report(st, splits_dir)
        o = rep["pretraining_overlap"]
        print("  pretraining overlap (rows = downstream split, cols = upstream split):")
        for fam in ("mp20", "mpfull"):
            print(f"    {fam}: {o[fam]}")
        print(f"    downstream test structures inside mpfull_train: {o['test_structures_seen_in_mpfull_train']}; "
              f"inside mp20_train: {o['test_structures_seen_in_mp20_train']}")
    else:
        print("  pretraining overlap skipped (no mp_id column or upstream splits not fetched)")
    out = Path(args.out) if args.out else project_root() / "outputs" / "validation" / f"{Path(args.root or args.metadata_only).name}.json"
    atomic_write_json(out, rep)
    print(f"overall ok: {rep.get('ok', 'n/a (metadata only)')}  report: {out}")
    if rep.get("ok") is False:
        sys.exit(1)


if __name__ == "__main__":
    main()

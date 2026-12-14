#!/usr/bin/env python
"""Draw the structure-level split of a Production DB v2 package once and write it to a committed CSV.

Stratified by crystal system. Structures that also occur in Production DB v1 keep v1's role (v1 test -> test, v1 train
-> train), so that neither dataset's test split leaks into training on the other. Refuses to overwrite.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import pandas as pd  # noqa: E402

from simxrd_ml.data.production_v2 import make_stratified_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--v1-structures", default="references/production_db_v1_metadata/structures.csv")
    ap.add_argument("--out", default="configs/data/production_v2_subset_split.csv")
    ap.add_argument("--n-val", type=int, default=48)
    ap.add_argument("--n-test", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists: the split is fixed and never re-drawn")
    st = pd.read_csv(Path(args.root) / "metadata" / "structures.csv")
    v1 = pd.read_csv(args.v1_structures)
    role = st.merge(v1[["mp_id", "split"]].rename(columns={"split": "v1"}), on="mp_id")
    force = {int(r.structure_id): {"test": "test", "val": "val"}.get(r.v1, "train") for r in role.itertuples()}
    sp = make_stratified_split(st, args.n_val, args.n_test, args.seed, force)
    sp.to_csv(out, index=False)
    print(pd.crosstab(sp["crystal_system"], sp["split"]), "\nforced:", force)


if __name__ == "__main__":
    main()

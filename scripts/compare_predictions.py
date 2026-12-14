#!/usr/bin/env python
"""Compare validation predictions of several runs on one dataset, with the breakdowns that matter here.

Each run is ``name=path/to/predictions_val.csv`` (columns ``xrd_row``, ``structure_index``, ``strain_rms_true``,
``strain_rms_pred``; produced by ``scripts/train.py`` or ``scripts/train_collab_cnn.py``). Metrics:

* overall MAE / RMSE / R² with **structure-level** bootstrap 95 % CIs;
* by **visibility class** (under the WPEM generator, strain components can be invisible: ``full`` =
  orthorhombic/monoclinic/triclinic; ``partial`` = cubic, trigonal, hexagonal, tetragonal), by WPEM crystal
  system, by ``rms_group``, and by pretraining membership of the structure (``mpfull_split``);
* paired MAE differences against ``--reference`` with structure-level bootstrap CIs (negative = better).

  python scripts/compare_predictions.py --data data/surrogate_v1_wpem --out outputs/compare/x.json \
      --reference modelC=outputs/collab/c_s0/predictions_val.csv other=...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simxrd_ml.evaluation.metrics import cluster_bootstrap, regression_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SYS = {1: "cubic", 2: "hexagonal", 3: "tetragonal", 4: "orthorhombic", 5: "trigonal", 6: "monoclinic", 7: "triclinic"}


def wpem_system(sg: int) -> int:
    return 7 if sg <= 2 else 6 if sg <= 15 else 4 if sg <= 74 else 3 if sg <= 142 else 5 if sg <= 167 else 2 if sg <= 194 else 1


def load(path: str, meta: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "strain_rms_true" not in df and "strain_rms" in df:
        df = df.rename(columns={"strain_rms": "strain_rms_true"})
    keep = ["xrd_row", "strain_rms_true", "strain_rms_pred"]
    return df[keep].merge(meta, on="xrd_row", how="left", validate="one_to_one")


def metrics(df: pd.DataFrame, n_boot: int) -> dict:
    m = regression_metrics(df.strain_rms_true, df.strain_rms_pred)
    if n_boot:
        for k in ("mae", "rmse"):
            fn = (lambda d: np.mean(np.abs(d.strain_rms_pred - d.strain_rms_true))) if k == "mae" else \
                (lambda d: np.sqrt(np.mean((d.strain_rms_pred - d.strain_rms_true) ** 2)))
            ci = cluster_bootstrap(df, fn, n_boot=n_boot)
            m[f"{k}_ci"] = [ci["ci_low"], ci["ci_high"]]
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default=None, help="name of the run used for paired differences")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    root = Path(args.data)
    st = pd.read_csv(root / "structures.csv")
    sm = pd.read_csv(root / "samples.csv")
    st["wsys"] = st["space_group_number"].map(wpem_system)
    st["visibility"] = np.where(st["wsys"].isin([4, 6, 7]), "full", "partial")
    meta = sm[["xrd_row", "structure_index", "rms_group"]].merge(
        st[["structure_index", "wsys", "visibility", "mp_id"]], on="structure_index")
    ov = ROOT / "outputs/pretraining_overlap.csv"
    if ov.exists():
        meta = meta.merge(pd.read_csv(ov)[["structure_index", "mpfull_split"]], on="structure_index", how="left")
    runs = dict(r.split("=", 1) for r in args.runs)
    frames = {k: load(v, meta) for k, v in runs.items()}
    out = {"data": str(root), "runs": runs, "results": {}}
    rows = []
    for name, df in frames.items():
        res = {"overall": metrics(df, args.n_boot)}
        for col in ("visibility", "wsys", "rms_group", "mpfull_split"):
            if col in df:
                res[col] = {str(SYS.get(g, g)) if col == "wsys" else str(g): metrics(d, 0) for g, d in df.groupby(col)}
        out["results"][name] = res
        o = res["overall"]
        rows.append({"run": name, "n": o["n"], "mae": o["mae"], "mae_ci": o.get("mae_ci"), "rmse": o["rmse"],
                     "r2": o.get("r2"), "mae_full": res["visibility"]["full"]["mae"],
                     "mae_partial": res["visibility"]["partial"]["mae"]})
    if args.reference:
        ref = frames[args.reference]
        out["paired_vs_reference"] = {}
        for name, df in frames.items():
            if name == args.reference:
                continue
            m = df.merge(ref[["xrd_row", "strain_rms_pred"]], on="xrd_row", suffixes=("", "_ref"))
            m["d"] = (m.strain_rms_pred - m.strain_rms_true).abs() - (m.strain_rms_pred_ref - m.strain_rms_true).abs()
            out["paired_vs_reference"][name] = {
                "all": cluster_bootstrap(m, lambda d: d["d"].mean(), n_boot=max(args.n_boot, 1)),
                "full": cluster_bootstrap(m[m.visibility == "full"], lambda d: d["d"].mean(), n_boot=max(args.n_boot, 1)),
            }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, default=float))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    if args.reference:
        for k, v in out["paired_vs_reference"].items():
            print(f"{k} - {args.reference}: all {v['all']} | full {v['full']}")


if __name__ == "__main__":
    main()

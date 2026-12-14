#!/usr/bin/env python
"""Test the surrogate hypotheses against the REAL Production DB v1 arrays (read-only, mmap).

1. **Ideal channel**: is the real ideal pattern exactly pymatgen sticks on the nearest bin (surrogate ideal)?
2. **Perturbed channel**: per-sample cosine similarity and max-normalised MAE between the real pattern and each
   surrogate's pattern for the same xrd_row (same structure, strain and seed), summarised by crystal system.
3. **Label observability on real data, no simulator assumed**: per structure, leave-one-out linear prediction of
   the (centred) perturbed pattern from (a) the axis strains a WPEM formula would see and (b) all three axis
   strains. If the extra axes add no predictive power for cubic/trigonal/hexagonal/tetragonal structures but do
   for orthorhombic/monoclinic/triclinic ones, part of the strain_rms label is invisible in the real data.

  python scripts/compare_real_vs_surrogate.py --real $SIMXRD_PRODUCTION_V1_ROOT \
      --surrogate S-W=data/surrogate_v1_wpem S-M=data/surrogate_v1_matgen --out outputs/real_vs_surrogate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simxrd_ml.data.paired import resolve_dataset_root  # noqa: E402

SYS = {1: "cubic", 2: "hexagonal", 3: "tetragonal", 4: "orthorhombic", 5: "trigonal", 6: "monoclinic", 7: "triclinic"}
VISIBLE = {1: ["strain_a"], 5: ["strain_a"], 2: ["strain_a", "strain_c"], 3: ["strain_a", "strain_c"],
           4: ["strain_a", "strain_b", "strain_c"], 6: ["strain_a", "strain_b", "strain_c"],
           7: ["strain_a", "strain_b", "strain_c"]}


def wpem_system(sg: int) -> int:
    return 7 if sg <= 2 else 6 if sg <= 15 else 4 if sg <= 74 else 3 if sg <= 142 else 5 if sg <= 167 else 2 if sg <= 194 else 1


def loo_r2(X: np.ndarray, Y: np.ndarray, ridge: float = 1e-10) -> float:
    """Leave-one-out R² of a linear map X (n×k, with intercept) → Y (n×d), pooled over outputs (hat-matrix form)."""
    Xi = np.hstack([np.ones((len(X), 1)), X])
    H = Xi @ np.linalg.solve(Xi.T @ Xi + ridge * np.eye(Xi.shape[1]), Xi.T)
    resid = Y - H @ Y
    loo = resid / np.clip(1 - np.diag(H), 1e-6, None)[:, None]
    tot = ((Y - Y.mean(0)) ** 2).sum()
    return float(1 - (loo**2).sum() / tot) if tot > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True)
    ap.add_argument("--surrogate", nargs="*", default=[], help="name=path of merged surrogate datasets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-samples", type=int, default=6000, help="random subset for channel comparisons")
    args = ap.parse_args()
    real = resolve_dataset_root(args.real)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(real / "structures.csv")
    sm = pd.read_csv(real / "samples.csv").merge(st[["structure_index", "space_group_number", "ideal_row"]]
                                                  if "ideal_row" in st else st[["structure_index", "space_group_number"]],
                                                  on="structure_index")
    sm["wsys"] = sm["space_group_number"].map(wpem_system)
    ideal_r = np.load(real / "ideal_xrd.npy", mmap_mode="r")
    pert_r = np.load(real / "perturbed_xrd.npy", mmap_mode="r")
    report: dict = {"real": str(real), "surrogates": {}}

    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(sm), size=min(args.max_samples, len(sm)), replace=False))
    sub = sm.iloc[rows].reset_index(drop=True)
    for spec in args.surrogate:
        name, path = spec.split("=", 1)
        sd = resolve_dataset_root(path)
        ideal_s = np.load(sd / "ideal_xrd.npy", mmap_mode="r")
        pert_s = np.load(sd / "perturbed_xrd.npy", mmap_mode="r")
        ir = np.asarray(ideal_r, dtype=np.float64)
        is_ = np.asarray(ideal_s, dtype=np.float64)
        d = np.abs(ir - is_).max(1)
        res = {"ideal_exact_rows": int((d == 0).sum()), "ideal_rows_within_1e-9": int((d < 1e-9).sum()),
               "ideal_max_abs_diff": float(d.max()), "n_ideal": int(len(d))}
        a = np.asarray(pert_r[sub.xrd_row.values], dtype=np.float64)
        b = np.asarray(pert_s[sub.xrd_row.values], dtype=np.float64)
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)
        an, bn = a / a.max(1, keepdims=True), b / b.max(1, keepdims=True)
        mae = np.abs(an - bn).mean(1)
        sub[f"cos_{name}"], sub[f"mae_{name}"] = cos, mae
        res["perturbed"] = {"cos_median": float(np.median(cos)), "cos_p05": float(np.quantile(cos, 0.05)),
                            "frac_cos_gt_0.999": float((cos > 0.999).mean()), "norm_mae_median": float(np.median(mae)),
                            "by_system": {SYS[k]: {"cos_median": float(np.median(g[f"cos_{name}"])), "n": len(g)}
                                          for k, g in sub.groupby("wsys")}}
        report["surrogates"][name] = res
        print(name, json.dumps(res, indent=1))
    if args.surrogate:
        sub.to_csv(out / "per_sample_similarity.csv", index=False)

    # 3. observability on real data
    obs = []
    for si, g in sm.groupby("structure_index"):
        Y = np.asarray(pert_r[g.xrd_row.values], dtype=np.float64)
        Y = Y / Y.max(1, keepdims=True)
        ws = int(g.wsys.iloc[0])
        r_vis = loo_r2(g[VISIBLE[ws]].values, Y)
        r_all = loo_r2(g[["strain_a", "strain_b", "strain_c"]].values, Y)
        r_one = loo_r2(g[["strain_a"]].values, Y)
        obs.append({"structure_index": si, "wsys": SYS[ws], "r2_visible": r_vis, "r2_all3": r_all, "r2_a_only": r_one,
                    "gain_all_vs_visible": r_all - r_vis})
    obs = pd.DataFrame(obs)
    obs.to_csv(out / "observability_real.csv", index=False)
    summ = obs.groupby("wsys")[["r2_a_only", "r2_visible", "r2_all3", "gain_all_vs_visible"]].median()
    report["observability_real_median_by_system"] = summ.to_dict(orient="index")
    print(summ.to_string(float_format=lambda v: f"{v:.4f}"))
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

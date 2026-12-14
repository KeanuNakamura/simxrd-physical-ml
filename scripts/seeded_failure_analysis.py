#!/usr/bin/env python
"""Why does proposal-seeded local refinement sometimes end worse than the full search? (validation split only)

Inputs: the proposal model's ``predictions_val.csv``, and the ``predictions_val.csv`` of
``scripts/physics_lattice_refine.py`` run without and with ``--init-predictions``. For every sample the refinement
objective is re-evaluated at the label, and the sample is classified:

  ok                 seeded result as good as the full search (score within ``--tol``)
  out_of_reach       the seed is further from the full-search optimum than the local grids can travel
  local_optimum      the better optimum was within reach but the grids settled elsewhere
and, independently, ``objective_wrong``: the method's own optimum scores higher than the label does AND is far from it
(the objective, not the search, is at fault).

Peak overlap of a structure: intensity-weighted mean number of other reflections within ``--overlap-deg`` of a
reflection. Writes ``failure_cases.csv`` and ``summary.json``.

  python scripts/seeded_failure_analysis.py --root "$SIMXRD_PRODUCTION_V1_ROOT" \
      --proposal outputs/prod_v1n/n12_Hhkl_lsq_s0/predictions_val.csv --full outputs/prod_v1/physics_refine \
      --seeded outputs/prod_v1/physics_refine_seeded_lsq_s0 --out outputs/prod_v1/seeded_failures
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.physics.refine import STEP, calibrate_profile, pattern_score  # noqa: E402
from simxrd_ml.physics.reflections import load_reference_crystals, orbit_cells  # noqa: E402

AX = ["strain_a", "strain_b", "strain_c"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--structures", default="data/production_v1_structures/structures.json.gz")
    ap.add_argument("--proposal", required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--seeded", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tol", type=float, default=1e-3, help="score deficit that counts as a worse optimum")
    ap.add_argument("--far", type=float, default=1e-3, help="axis error (symmetry-aware, max over axes) that is 'far'")
    ap.add_argument("--overlap-deg", type=float, default=0.3)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(args.device)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    full = pd.read_csv(Path(args.full) / "predictions_val.csv").set_index("xrd_row")
    seeded = pd.read_csv(Path(args.seeded) / "predictions_val.csv").set_index("xrd_row").loc[full.index]
    prop = pd.read_csv(args.proposal).set_index("xrd_row").loc[full.index]
    sargs = json.loads((Path(args.seeded) / "results.json").read_text())["args"]
    fargs = json.loads((Path(args.full) / "results.json").read_text())["args"]
    if set(full["split"].unique() if "split" in full else ["val"]) - {"val", "validation", "valid"}:
        raise RuntimeError("validation split only")
    # the local grids recentre each level while shrinking 4x: total travel per axis = h (1 + 1/4 + 1/16 ...)
    r = 2.0 / (sargs["fine_points"] - 1)
    reach = sargs["init_half"] * sum(r**k for k in range(sargs["levels"]))

    L0 = np.load(root / "lattice_before.npy", mmap_mode="r")
    Y = np.load(root / "perturbed_xrd.npy", mmap_mode="r")
    first = full.reset_index().groupby("structure_index")["xrd_row"].min()
    crystals = load_reference_crystals(args.structures, {int(k): np.asarray(L0[int(v)]) for k, v in first.items()})
    kernels, _, _ = calibrate_profile(root, args.structures, fargs["band_deg"], fargs["kernel_half_deg"], device)
    band_bins = int(round(fargs["band_deg"] / STEP))

    overlap, n_refl, orbit_size = {}, {}, {}
    for si, c in crystals.items():
        tt, w = c.two_theta, c.intensity / c.intensity.sum()
        near = (np.abs(tt[:, None] - tt[None]) < args.overlap_deg).sum(1) - 1
        overlap[si], n_refl[si] = float((w * near).sum()), len(tt)

    rows = []
    for row in full.index:
        si = int(full.at[row, "structure_index"])
        c = crystals[si]
        t = full.loc[row, [f"{a}_true" for a in AX]].to_numpy(float)
        e_img, d_img = orbit_cells(c, t[None])
        orb = e_img[0][np.abs(d_img[0]).max(-1) < 1e-6]
        orbit_size[si] = len(np.unique(np.round(orb, 9), axis=0))
        pts = {"proposal": prop.loc[row, [f"{a}_pred" for a in AX]].to_numpy(float),
               "full": full.loc[row, [f"{a}_pred" for a in AX]].to_numpy(float),
               "seeded": seeded.loc[row, [f"{a}_pred" for a in AX]].to_numpy(float)}
        y = torch.tensor(np.asarray(Y[int(row)]), dtype=torch.float32, device=device)
        sc = pattern_score(y, c, np.stack([t, pts["proposal"], pts["full"], pts["seeded"]]), kernels, band_bins, device)

        def near_err(p, orb=orb):  # max-axis distance to the nearest symmetry-equivalent label
            return float(np.abs(orb - p).max(1).min())

        # distance from the proposal to the full-search optimum, in the description nearest to the proposal
        f_img, fd = orbit_cells(c, pts["full"][None])
        f_orb = f_img[0][np.abs(fd[0]).max(-1) < 1e-6]
        rows.append(dict(xrd_row=int(row), structure_index=si, crystal_system=full.at[row, "crystal_system"],
                         rms_group=full.at[row, "rms_group"], max_abs_strain=float(np.abs(t).max()),
                         score_label=sc[0], score_proposal=sc[1], score_full=sc[2], score_seeded=sc[3],
                         err_proposal=near_err(pts["proposal"]), err_full=near_err(pts["full"]),
                         err_seeded=near_err(pts["seeded"]),
                         proposal_to_full=float(np.abs(f_orb - pts["proposal"]).max(1).min()),
                         overlap=overlap[si], n_reflections=n_refl[si], orbit_size=orbit_size[si]))
    df = pd.DataFrame(rows)
    worse = df["score_seeded"] < df["score_full"] - args.tol
    df["category"] = np.where(~worse, "ok", np.where(df["proposal_to_full"] > reach, "out_of_reach", "local_optimum"))
    for m in ("full", "seeded"):
        df[f"objective_wrong_{m}"] = (df[f"score_{m}"] > df["score_label"] + 1e-6) & (df[f"err_{m}"] > args.far)
        df[f"search_missed_{m}"] = (df[f"score_{m}"] < df["score_label"] - 1e-6) & (df[f"err_{m}"] > args.far)
    df.to_csv(out / "failure_cases.csv", index=False)

    f = df[worse]
    res = dict(provenance="production_v1", split="val", test_evaluated=False, samples=len(df), tol=args.tol,
               far=args.far, reach=reach, n_worse=int(worse.sum()),
               categories=df["category"].value_counts().to_dict(),
               worse_by_system={k: [int(v), int((df["crystal_system"] == k).sum())]
                                for k, v in f["crystal_system"].value_counts().items()},
               worse_structures=int(f["structure_index"].nunique()),
               worse_top_structures=f["structure_index"].value_counts().head(8).to_dict(),
               median=dict(worse=f[["err_proposal", "proposal_to_full", "overlap", "n_reflections", "orbit_size",
                                    "max_abs_strain"]].median().to_dict(),
                           ok=df[~worse][["err_proposal", "proposal_to_full", "overlap", "n_reflections", "orbit_size",
                                          "max_abs_strain"]].median().to_dict()),
               far_errors={m: dict(n=int((df[f"err_{m}"] > args.far).sum()),
                                   objective_wrong=int(df[f"objective_wrong_{m}"].sum()),
                                   search_missed=int(df[f"search_missed_{m}"].sum())) for m in ("full", "seeded")},
               proposal_error_quantiles=df["err_proposal"].quantile([0.5, 0.9, 0.95, 0.99]).to_dict(),
               frac_proposal_within_reach_of_label=float((df["err_proposal"] <= reach).mean()))
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

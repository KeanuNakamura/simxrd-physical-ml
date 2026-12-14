#!/usr/bin/env python
"""Proposal-seeded refinement of the six lattice-parameter ratios (a, b, c, alpha, beta, gamma: deformed / initial).

A trained model's axis-strain estimate starts a derivative-free local refinement (cross-entropy method,
``simxrd_ml.physics.refine.refine_cem``) of the cell against the measured pattern. ``--free axes`` refines the three
axis ratios, ``--free all`` also the three angle ratios (starting from "unchanged"). ``--known a,gamma`` holds the
named ratios fixed at their labelled values: conditional inference with known physical parameters.

Production DB v1 varies only the axis lengths, so on v1 ``--free all`` measures what freeing the angles *costs* (the
true angle ratios are exactly 1); it does not measure accuracy on sheared cells, and nothing here is a v2 result.

  python scripts/cell_refine6.py --root "$SIMXRD_PRODUCTION_V1_ROOT" --free all \
      --proposal outputs/prod_v1n/n12_Hhkl_lsq_s0/predictions_val.csv --out outputs/prod_v1/cell_refine6/all

Errors are against the nearest symmetry-equivalent description of the labelled cell (all six ratios) and, as
``*_label``, against the labelled description itself. Validation split only; the test split is refused.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.data.corruptions import apply_corruption  # noqa: E402
from simxrd_ml.physics.refine import START, STEP, calibrate_profile, refine_cem  # noqa: E402
from simxrd_ml.physics.reflections import cell_params, load_reference_crystals, orbit_cells  # noqa: E402

NAMES = ["a", "b", "c", "alpha", "beta", "gamma"]
AXES = ["strain_a", "strain_b", "strain_c"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--structures", default="data/production_v1_structures/structures.json.gz")
    ap.add_argument("--proposal", required=True, help="predictions_val.csv with xrd_row and strain_{a,b,c}_pred")
    ap.add_argument("--out", required=True)
    ap.add_argument("--free", default="all", choices=["axes", "all"])
    ap.add_argument("--known", default="", help="comma list of ratios held at the label: " + ",".join(NAMES))
    ap.add_argument("--sigma-len", type=float, default=1.5e-3, help="initial search sigma of an axis ratio")
    ap.add_argument("--sigma-ang", type=float, default=1.5e-3, help="initial search sigma of an angle ratio")
    ap.add_argument("--nuisance", default="", help="comma list of fitted nuisance parameters: zero_shift,broaden")
    ap.add_argument("--sigma-zero-shift", type=float, default=0.03, help="initial search sigma, degrees 2-theta")
    ap.add_argument("--sigma-broaden", type=float, default=0.05, help="initial search sigma, degrees 2-theta")
    ap.add_argument("--corrupt", default="", help="'kind level' applied to the measured patterns "
                    "(simxrd_ml.data.corruptions), e.g. 'zero_shift 0.02'; labels unchanged")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--pop", type=int, default=384)
    ap.add_argument("--elite", type=int, default=24)
    ap.add_argument("--every", type=int, default=1, help="use samples with sample_in_structure %% K == 0")
    ap.add_argument("--band-deg", type=float, default=5.0)
    ap.add_argument("--kernel-half-deg", type=float, default=1.2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(args.device)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    known = [k for k in args.known.split(",") if k]
    if set(known) - set(NAMES):
        raise ValueError(f"--known takes names from {NAMES}")

    sa = pd.read_csv(root / "samples.csv")
    sa = sa[sa["split"].isin(("val", "validation", "valid"))]
    prop = pd.read_csv(args.proposal).set_index("xrd_row")[[f"{a}_pred" for a in AXES]]
    sa = sa[sa["xrd_row"].isin(prop.index) & (sa["sample_in_structure"] % args.every == 0)]
    L0 = np.load(root / "lattice_before.npy", mmap_mode="r")
    Y = np.load(root / "perturbed_xrd.npy", mmap_mode="r")
    first = sa.groupby("structure_index")["xrd_row"].min()
    crystals = load_reference_crystals(args.structures, {int(k): np.asarray(L0[int(v)]) for k, v in first.items()})
    kernels, _, _ = calibrate_profile(root, args.structures, args.band_deg, args.kernel_half_deg, device)
    band_bins = int(round(args.band_deg / STEP))

    sigma = np.array([args.sigma_len] * 3 + [args.sigma_ang if args.free == "all" else 0.0] * 3)
    fixed = np.array([n in known for n in NAMES])
    sigma[fixed] = 0.0
    nuisance = tuple(k for k in args.nuisance.split(",") if k)
    nsig = np.array([{"zero_shift": args.sigma_zero_shift, "broaden": args.sigma_broaden}[k] for k in nuisance])
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rows, t0 = [], time.time()
    for si, c in crystals.items():
        p0 = cell_params(c.G0)
        for r in sa[sa["structure_index"] == si].itertuples():
            row = int(r.xrd_row)
            label = np.concatenate([[getattr(r, a) for a in AXES], np.zeros(3)])  # v1: the angles do not change
            start = np.concatenate([prop.loc[row].to_numpy(float), np.zeros(3)])
            start[fixed] = label[fixed]
            y = torch.tensor(np.asarray(Y[row]), dtype=torch.float32, device=device)
            if args.corrupt:
                kind, level = args.corrupt.split()
                y = apply_corruption({"ideal": torch.zeros_like(y)[None], "perturbed": y[None]},
                                     {"kind": kind, "level": float(level)}, START, STEP, gen)["perturbed"][0]
            x, sc = refine_cem(y, c, kernels, band_bins, device, np.concatenate([start, np.zeros(len(nuisance))]),
                               np.concatenate([sigma, nsig]), iters=args.iters, pop=args.pop, elite=args.elite,
                               seed=args.seed + row, nuisance=nuisance)
            fitted = {f"{k}_fit": float(x[6 + i]) for i, k in enumerate(nuisance)}
            x = x[:6]
            e_img, d_img = orbit_cells(c, label[None, :3])
            orb = np.concatenate([e_img[0], d_img[0] / p0[3:]], 1)  # every description, as six ratios minus one
            if args.free == "axes":  # the angles are not refined: only descriptions with unchanged angles count
                orb = orb[np.abs(orb[:, 3:]).max(1) < 1e-8]
            k = np.abs(orb - x).mean(1).argmin()
            near = orb[k]
            rows.append(dict(xrd_row=row, structure_index=si, crystal_system=r.crystal_system, rms_group=r.rms_group,
                             score=sc, **fitted, **{f"{n}_pred": 1 + x[i] for i, n in enumerate(NAMES)},
                             **{f"{n}_true": 1 + near[i] for i, n in enumerate(NAMES)},
                             **{f"{n}_label": 1 + label[i] for i, n in enumerate(NAMES)},
                             len_ae_sym=float(np.abs(near[:3] - x[:3]).mean()),
                             ang_ae_sym=float(np.abs(near[3:] - x[3:]).mean()),
                             len_ae_label=float(np.abs(label[:3] - x[:3]).mean()),
                             ang_ae_label=float(np.abs(label[3:] - x[3:]).mean()),
                             ang_ae_deg=float(np.abs((near[3:] - x[3:]) * p0[3:]).mean()),
                             proposal_len_ae_label=float(np.abs(label[:3] - prop.loc[row].to_numpy(float)).mean())))
    seconds = time.time() - t0
    df = pd.DataFrame(rows)
    df.to_csv(out / "predictions_val.csv", index=False)
    cols = ["len_ae_sym", "ang_ae_sym", "len_ae_label", "ang_ae_label", "ang_ae_deg", "proposal_len_ae_label"]
    free_len = [i for i in range(3) if not fixed[i]]
    res = dict(method="proposal-seeded cross-entropy refinement of lattice-parameter ratios",
               provenance="production_v1", split="val", test_evaluated=False,
               note="v1 has axis-length strain only: true angle ratios are 1; not a v2 result",
               free=args.free, known=known, nuisance=list(nuisance), corrupt=args.corrupt,
               nuisance_fit_mean={f"{k}_fit": float(df[f"{k}_fit"].mean()) for k in nuisance},
               nuisance_fit_std={f"{k}_fit": float(df[f"{k}_fit"].std()) for k in nuisance}, free_axis_ratios=[NAMES[i] for i in free_len],
               structures=len(crystals), samples=len(df), seconds_per_sample=seconds / max(len(df), 1),
               renders_per_sample=args.iters * args.pop, args=vars(args),
               mae=df[cols].mean().to_dict(), median_ae=df[cols].median().to_dict(),
               pct_len_over_1e3=float(100 * (df["len_ae_sym"] > 1e-3).mean()),
               mae_by_system=df.groupby("crystal_system")[cols].mean().to_dict("index"))
    if known:  # error of the ratios that were actually inferred, in the labelled description
        err = np.abs(df[[f"{NAMES[i]}_pred" for i in free_len]].to_numpy()
                     - df[[f"{NAMES[i]}_label" for i in free_len]].to_numpy())
        res["free_len_ae_label"] = float(err.mean())
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("samples", "seconds_per_sample", "mae", "median_ae", "pct_len_over_1e3")
                      } | ({"free_len_ae_label": res["free_len_ae_label"]} if known else {}), indent=1))


if __name__ == "__main__":
    main()

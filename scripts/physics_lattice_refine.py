"""Interpretable physics baseline: indexed whole-pattern lattice refinement (no learning).

For every sample the reference crystal's reflections (Miller indices and intensities from pymatgen, in the dataset's
cell setting) are moved to the positions a trial deformation predicts, convolved with an empirical instrument profile, and
compared with the perturbed pattern (cosine similarity). The deformation is found by a coarse-to-fine grid search
over the three axis-length strains. The only calibration is the instrument profile (peak shape and shift per
2-theta band), averaged from isolated peaks of the unstrained *training* patterns, as one would calibrate an
instrument on a standard; no strain label is fitted. The reference intensities are kept fixed (the strain
dependence of intensities is ignored).

  python scripts/physics_lattice_refine.py --root "$SIMXRD_PRODUCTION_V1_ROOT" --out outputs/prod_v1/physics_refine

Validation (or train) split only; the test split is refused. Structures whose stored description cannot be put in
the dataset's cell setting are skipped and counted (``coverage`` in results.json).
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

from simxrd_ml.physics.refine import STEP, calibrate_profile, refine, refine_adaptive  # noqa: E402
from simxrd_ml.physics.reflections import cell_params, deform_metric, load_reference_crystals, orbit  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--structures", default="data/production_v1_structures/structures.json.gz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-strain", type=float, default=0.012)
    ap.add_argument("--coarse-points", type=int, default=25)
    ap.add_argument("--fine-points", type=int, default=9)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=4, help="coarse maxima that are refined")
    ap.add_argument("--band-deg", type=float, default=5.0, help="2-theta band width of the instrument profile")
    ap.add_argument("--kernel-half-deg", type=float, default=1.2)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="first N structures only (smoke test)")
    ap.add_argument("--init-predictions", default=None, nargs="+",
                    help="predictions CSV(s) of trained models (xrd_row, strain_{a,b,c}_pred): refine locally around "
                         "the estimates (one start per file; the first is the proposal) instead of running the coarse "
                         "search; samples a file lacks are skipped")
    ap.add_argument("--random-starts", type=int, default=0, help="extra starts: proposal + N(0, sigma) per axis")
    ap.add_argument("--random-sigma", type=float, default=2e-3)
    ap.add_argument("--escalate", default="none", choices=["none", "full", "wide"],
                    help="when the seeded result hits the edge of the local search: rerun with a coarse search")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-half", type=float, default=2e-3, help="half-width of the first local grid when seeded")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(args.device)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split_names = {"val": ("val", "validation", "valid"), "train": ("train",)}[args.split]
    sa = pd.read_csv(root / "samples.csv")
    sa = sa[sa["split"].isin(split_names)]
    L0 = np.load(root / "lattice_before.npy", mmap_mode="r")
    Y = np.load(root / "perturbed_xrd.npy", mmap_mode="r")
    first = sa.groupby("structure_index")["xrd_row"].min()
    if args.limit:
        first = first.iloc[: args.limit]
    crystals = load_reference_crystals(args.structures, {int(k): np.asarray(L0[int(v)]) for k, v in first.items()})
    kernels, counts, n_cal = calibrate_profile(root, args.structures, args.band_deg, args.kernel_half_deg, device)
    band_bins = int(round(args.band_deg / STEP))
    np.savez(out / "instrument_profile.npz", kernels=kernels.cpu().numpy(), peaks_per_band=counts, band_deg=args.band_deg)
    axes = ["strain_a", "strain_b", "strain_c"]
    init = None
    if args.init_predictions:
        init = [pd.read_csv(f).set_index("xrd_row")[[f"{a}_pred" for a in axes]] for f in args.init_predictions]
    rng = np.random.default_rng(args.seed)
    rows, t0 = [], time.time()
    for si, c in crystals.items():
        p0 = cell_params(c.G0)
        for _, r in sa[sa["structure_index"] == si].iterrows():
            y = torch.tensor(np.asarray(Y[int(r["xrd_row"])]), dtype=torch.float32, device=device)
            row, esc = int(r["xrd_row"]), False
            if init is None:
                e, sc = refine(y, c, kernels, band_bins, device, args)
            else:
                if any(row not in f.index for f in init):
                    continue
                starts = np.stack([f.loc[row].to_numpy(float) for f in init])
                if args.random_starts:
                    starts = np.concatenate([starts, starts[:1] + rng.normal(0, args.random_sigma,
                                                                              (args.random_starts, 3))])
                e, sc, esc = refine_adaptive(y, c, kernels, band_bins, device, args, starts, escalate=args.escalate)
            t = r[axes].to_numpy(float)
            # symmetry-equivalent labels that stay on the axial-only manifold
            img = cell_params(orbit(deform_metric(c.G0, t[None]), c.rots))[0]
            alt = (img[:, :3] / p0[:3] - 1)[np.abs(img[:, 3:] - p0[3:]).max(-1) < 1e-6]
            rows.append(dict(xrd_row=int(r["xrd_row"]), structure_index=si, crystal_system=r["crystal_system"],
                             rms_group=r["rms_group"], score=sc, escalated=bool(esc),
                             **{f"{a}_true": t[i] for i, a in enumerate(axes)},
                             **{f"{a}_pred": e[i] for i, a in enumerate(axes)},
                             axis_ae=float(np.abs(e - t).mean()), axis_ae_sym=float(np.abs(alt - e).mean(1).min()),
                             sorted_ae=float(np.abs(np.sort(e) - np.sort(t)).mean()),
                             mean_ae=float(abs(e.mean() - t.mean())), dev_ae=float(abs(e.std() - t.std())),
                             rms_ae=float(abs(np.sqrt((e**2).mean()) - np.sqrt((t**2).mean())))))
    seconds = time.time() - t0
    df = pd.DataFrame(rows)
    df.to_csv(out / f"predictions_{args.split}.csv", index=False)
    cols = ["axis_ae", "axis_ae_sym", "sorted_ae", "mean_ae", "dev_ae", "rms_ae"]
    res = dict(method="indexed whole-pattern lattice refinement (grid search, fixed reference intensities)"
               + (" seeded by a model's predictions (local search only)" if init is not None else ""),
               provenance="production_v1", split=args.split, test_evaluated=False,
               coverage=dict(structures_used=len(crystals), structures_in_split=int(sa["structure_index"].nunique()
                                                                                     if not args.limit else len(first)),
                             samples=len(df)),
               calibration=dict(source="train split, strain_rms == 0", structures=n_cal, peaks_per_band=counts.tolist()),
               seconds_per_sample=seconds / max(len(df), 1), args=vars(args),
               mae=df[cols].mean().to_dict(), median_ae=df[cols].median().to_dict(),
               mae_by_system=df.groupby("crystal_system")[cols].mean().to_dict("index"),
               mae_by_rms_group=df.groupby("rms_group")[cols].mean().to_dict("index"))
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("coverage", "seconds_per_sample", "mae", "median_ae")}, indent=1))
    print((df.groupby("crystal_system")[cols].mean() * 1e6).round(0))


if __name__ == "__main__":
    main()

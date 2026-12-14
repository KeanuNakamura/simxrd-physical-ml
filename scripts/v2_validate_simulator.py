#!/usr/bin/env python
"""Check the GPU re-implementation of the Production DB v2 forward model against the real v2 subset patterns.

For every --every-th sample the stored parameters (cell, size, thermal, geometry, per-peak orientation factors,
background coefficients) are rendered with ``simxrd_ml.simulation.v2_torch`` and compared with the stored pattern. If the
re-implementation is right, the residual is the generator's uniform noise: its standard deviation equals
max * noise_ratio / sqrt(12). Also checked: the ideal channel and the intensities computed from the crystal structure.
Audit only: the traces used here are never model inputs.

  python scripts/v2_validate_simulator.py --root data/production_v2_subset/Production_v2_Representative_Subset
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.simulation import v2_torch as vt  # noqa: E402
from simxrd_ml.simulation.v2_crystal import crystal_factors  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--bands", type=int, nargs="+", default=[40, 64])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/v2/simulator_validation")
    args = ap.parse_args()
    root, dev = Path(args.root), torch.device(args.device)
    cells = [json.loads(line)["conventional"] for line in open(root / "structures" / "atoms.jsonl")]
    bank = vt.CrystalBank([crystal_factors(c["lattice_A"], c["fractional"], c["numbers"]) for c in cells], dev)
    P = np.load(root / "arrays" / "perturbed_xrd.npy", mmap_mode="r")
    ideal = np.load(root / "arrays" / "ideal_xrd.npy")
    sims = {nb: vt.V2Simulator(bank, nb) for nb in args.bands}

    mine = torch.cat([vt.ideal_sticks(sims[args.bands[0]], torch.arange(i, min(i + 32, len(cells)), device=dev))
                      for i in range(0, len(cells), 32)]).cpu().numpy()
    num = (mine * ideal).sum(1)
    cos = num / np.linalg.norm(mine, axis=1) / np.linalg.norm(ideal, axis=1)
    report = {"ideal_channel": {"cosine_min": float(cos.min()), "cosine_median": float(np.median(cos)),
                                "max_abs_diff_median": float(np.median(np.abs(mine - ideal).max(1)))}}

    rows = []
    x = vt.START + vt.STEP * np.arange(vt.NBINS)
    with open(root / "metadata" / "sample_metadata.jsonl") as f:
        for i, line in enumerate(f):
            if i % args.every:
                continue
            r = json.loads(line)
            t, a = r["profile_trace"], r["arguments"]
            k = r["zero_shift"]["bins"]
            f32 = lambda v: torch.tensor([v], dtype=torch.float32, device=dev)  # noqa: E731
            mu = torch.tensor(t["peak_2theta_deg"], dtype=torch.float64, device=dev)
            w = torch.tensor(t["peak_weights"], dtype=torch.float32, device=dev)
            rec = {"sample": i, "size_nm": a["GrainSize"] / 10, "noise_ratio": a["mixture_noise_ratio"], "n_peaks": len(mu)}
            bg = np.poly1d(t["background_coefficients"])(x)
            bg = np.flip((bg - bg.min()) / (bg - bg.min()).max())
            obs = np.asarray(P[i])
            lo, hi = max(k, 0) + 5, vt.NBINS + min(k, 0) - 5
            # raw structure-factor intensities x thermal factor vs the trace's weights before orientation
            L1 = torch.tensor(np.array(t["engine_lattice"]), device=dev)[None]
            s_, tt_, I_, _ = sims[args.bands[0]].peaks(torch.tensor([i // 33], device=dev), L1, f32(a["thermo_vib"]))
            ref = np.asarray(t["raw_peak_intensity"]) * np.asarray(t["thermal_factors"])
            rec["intensity_sum_ratio"] = float(I_.sum() / I_.max() / (ref.sum() / ref.max()))
            for nb, sim in sims.items():
                K = sim.kernels_ft(vt.PatternParams(f32(a["GrainSize"] / 10), f32(a["thermo_vib"]), f32(a["L"]), f32(a["H"]),
                                                    f32(a["S"])))
                y = sim.render(torch.zeros(len(mu), dtype=torch.long, device=dev), mu, w, 1, K)[0].double().cpu().numpy()
                m = y.max()
                z = y + bg * m * a["background_ratio"] + 0.5 * m * a["mixture_noise_ratio"]
                z = np.roll(z, k)[lo:hi]
                o = obs[lo:hi]
                sc = (o @ z) / (z @ z)
                res = o - sc * z
                sd = sc * m * a["mixture_noise_ratio"] / np.sqrt(12)
                rec[f"excess_{nb}"] = float(res.std() / sd)
                rec[f"model_err_{nb}"] = float(np.sqrt(max(res.var() - sd**2, 0)) / (sc * m))  # rms, rel. to pattern max
            rows.append(rec)
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_sample.csv", index=False)
    q = [0.05, 0.5, 0.95, 0.99, 1.0]
    for nb in args.bands:
        report[f"bands_{nb}"] = {"residual_std_over_noise_std": dict(zip(map(str, q), df[f"excess_{nb}"].quantile(q).round(4))),
                                 "rms_model_error_rel_max": dict(zip(map(str, q), df[f"model_err_{nb}"].quantile(q).round(6)))}
    report["intensity_sum_ratio"] = {"min": float(df.intensity_sum_ratio.min()), "max": float(df.intensity_sum_ratio.max())}
    report["n_samples"] = len(df)

    sampler = vt.V2Sampler(sims[args.bands[0]])
    for B in (64, 256):
        idx = torch.randint(0, len(bank), (B,), device=dev)
        sampler.patterns(sampler.draw(idx))
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            sampler.patterns(sampler.draw(idx))
        torch.cuda.synchronize()
        report[f"patterns_per_s_batch{B}"] = round(5 * B / (time.time() - t0), 1)
    atomic_write_json(out / "report.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

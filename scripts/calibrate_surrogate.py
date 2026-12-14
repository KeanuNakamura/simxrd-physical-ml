#!/usr/bin/env python
"""Calibrate the surrogate simulator against the only Production DB v1 patterns available here: the perturbed
curves in the collaborator's Model C demo figures (test indices 1, 16, 26 = structure 11, mp-1023320).

The orange curve of each ``input_test_N.png`` is digitized (top-most curve pixel per image column, axes
calibrated from the frame: x 10..79.98, y -5..105), and pysimxrd parameters are grid-searched to minimize the
squared difference to the simulated pattern (column-wise max of the 0.02° grid, the same rendering). The
orientation jitter is switched off during the fit (its mean is 1). Output: outputs/surrogate_v1/calibration.json

  python scripts/calibrate_surrogate.py --structures data/production_v1_structures/structures.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simxrd_ml.simulation.pysimxrd_profile import (  # noqa: E402
    GRID,
    PysimxrdParams,
    conventional_cell,
    perturbed_pattern,
    stick_pattern,
    strain_lattice,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "references/model_c/model_baseline/demo_outputs_model_c"
# demo test index -> sample_in_structure of structure 11 (README: indices 1, 16, 26 share structure 11)
DEMO_SAMPLES = {1: 1, 16: 16, 26: 26}


def digitize(png: Path):
    im = mpimg.imread(png)[..., :3]
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    orange = (r > 0.8) & (g > 0.2) & (g < 0.55) & (b < 0.25)
    dark = im.sum(-1) < 0.6
    ys, xs = np.nonzero(orange)
    c0, c1 = xs.min(), xs.max()
    rows = np.nonzero(dark[:, c0:c1].sum(1) > 0.5 * (c1 - c0))[0]
    lower = rows[rows > ys.min() - 40]
    top, bot = lower.min() + 0.5, lower.max() - 0.5  # frame lines are 2 px
    cols = np.arange(c0, c1 + 1)
    yv = np.full(len(cols), np.nan)
    for i, c in enumerate(cols):
        rr = np.nonzero(orange[:, c])[0]
        if rr.size:
            yv[i] = 105 - (rr.min() - top) / (bot - top) * 110
    xv = 10 + (cols - c0) / (c1 - c0) * (GRID[-1] - 10)
    return xv, yv


def column_max(pattern, xv):
    edges = np.concatenate([[xv[0] - 1e-9], (xv[1:] + xv[:-1]) / 2, [xv[-1] + 1e-9]])
    idx = np.clip(np.searchsorted(edges, GRID) - 1, 0, len(xv) - 1)
    out = np.full(len(xv), -np.inf)
    np.maximum.at(out, idx, pattern)
    # columns without a grid point: interpolate
    bad = ~np.isfinite(out)
    out[bad] = np.interp(xv[bad], GRID, pattern)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structures", required=True)
    ap.add_argument("--metadata", default=str(ROOT / "references/production_db_v1_metadata"))
    ap.add_argument("--out", default=str(ROOT / "outputs/surrogate_v1/calibration.json"))
    args = ap.parse_args()
    from pymatgen.core import Structure

    with gzip.open(args.structures, "rt") as fh:
        st = Structure.from_dict(json.load(fh)["11"])
    sm = pd.read_csv(Path(args.metadata) / "samples.csv")
    lat, pos, num = conventional_cell(st)
    real, sticks = {}, {}
    for ti, k in DEMO_SAMPLES.items():
        real[ti] = digitize(DEMO / f"test_index_{ti}" / f"input_test_{ti}.png")
        r = sm[(sm.structure_index == 11) & (sm.sample_in_structure == k)].iloc[0]
        sticks[ti] = stick_pattern(strain_lattice(lat, (r.strain_a, r.strain_b, r.strain_c)), pos, num)

    def loss(p: PysimxrdParams) -> tuple[float, dict]:
        per = {}
        for ti, (xv, yv) in real.items():
            sim = column_max(perturbed_pattern(*sticks[ti], p, np.random.default_rng(0)), xv)
            ok = np.isfinite(yv)
            per[ti] = float(np.mean((sim[ok] - yv[ok]) ** 2))
        return float(np.mean(list(per.values()))), per

    res = []
    grid = itertools.product([10, 15, 20, 30, 40, 60, 80, 120, 200, 400], [0.0, 0.05, 0.1, 0.2],
                             [250.0, 500.0, 1000.0])
    for gs, tv, dist in grid:
        p = PysimxrdParams(grainsize=gs, thermo_vibration=tv, dis_detector2sample=dist, orientation=(0.0, 0.0))
        m, per = loss(p)
        res.append({"grainsize": gs, "thermo_vibration": tv, "dis_detector2sample": dist, "mse": m,
                    **{f"mse_test{k}": v for k, v in per.items()}})
    df = pd.DataFrame(res).sort_values("mse")
    default = df[(df.grainsize == 20) & (df.thermo_vibration == 0.1) & (df.dis_detector2sample == 500)].iloc[0]
    out = {"method": __doc__.strip().splitlines()[0], "n_real_patterns": len(real),
           "pysimxrd_default": default.to_dict(), "best": df.iloc[0].to_dict(), "top10": df.head(10).to_dict("records")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(df.head(10).to_string(index=False))
    print("pysimxrd default:", default.to_dict())


if __name__ == "__main__":
    main()

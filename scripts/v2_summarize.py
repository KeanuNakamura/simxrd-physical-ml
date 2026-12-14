#!/usr/bin/env python
"""Score Production DB v2 subset predictions of any model with one set of rules (validation only).

Errors of the lattice-parameter ratios (x1e-6) are recomputed from the raw predictions in three ways:

* ``labelled``: against the labelled axes;
* ``sym``: against the nearest description that is equivalent by the *exact* symmetry of the reference crystal (the same
  powder pattern, so no method can tell them apart). Main metric;
* ``near``: the same with the near-symmetry of the reference (0.1 A): for crystals whose axes are almost, but not exactly,
  equivalent. Secondary: it shows how much of the error is axis ambiguity.

"Nearest" = smallest Frobenius norm of the strain-tensor difference; models that predict lengths only are matched on the
lengths. Confidence intervals: structure-level bootstrap. ``frac_0.1pct``: patterns with all three lengths within 0.1 %.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.data.production_v2 import open_dataset  # noqa: E402
from simxrd_ml.evaluation.metrics import cluster_bootstrap  # noqa: E402
from simxrd_ml.models.v2_proposer import nearest_image, orbit_targets  # noqa: E402
from simxrd_ml.physics.reflections import laue_rotations_of_cell  # noqa: E402
from simxrd_ml.simulation.v2_torch import cell_parameters  # noqa: E402
from simxrd_ml.utils.config import load_config  # noqa: E402

LEN, ANG = ["strain_a", "strain_b", "strain_c"], ["dratio_alpha", "dratio_beta", "dratio_gamma"]


class Scorer:
    def __init__(self, cfg: str):
        d = open_dataset(load_config(cfg, [])["data"])
        self.samples = d.samples.set_index("xrd_row")
        self.L0, self.L1 = np.asarray(d._array("lattice_before.npy")), np.asarray(d._array("lattice_after.npy"))
        if len(self.L0) == len(self.samples):  # one reference per sample
            self.L0 = {i: L for i, L in zip(self.samples["structure_index"], self.L0)}
        self.cells = d.conventional_cells()
        self.rots = {m: {i: laue_rotations_of_cell(c["lattice"], c["frac"], c["numbers"], symprec=p) for i, c in self.cells.items()}
                     for m, p in (("sym", 1e-3), ("near", 0.1))}

    def errors(self, df: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
        s = self.samples.loc[df["xrd_row"]]
        if (s["split"] == "test").any():
            raise SystemExit("the test split is sealed")
        st = s["structure_index"].to_numpy()
        L0 = torch.tensor(np.stack([self.L0[i] for i in st]), dtype=torch.float64)
        ang0 = cell_parameters(L0)[:, 3:].numpy()
        P = {"len": df[[f"{c}_pred" for c in LEN]].to_numpy(float)}
        if f"{ANG[0]}_pred" in df:
            P["ang"] = df[[f"{c}_pred" for c in ANG]].to_numpy(float)
        out = {"labelled": {"len": np.abs(P["len"] - s[LEN].to_numpy(float))}}
        if "ang" in P:
            out["labelled"]["ang"] = np.abs(P["ang"] - s[ANG].to_numpy(float))
        for mode, rots in self.rots.items():
            R = np.zeros((len(df), 48, 3, 3))
            n = np.array([len(rots[i]) for i in st])
            for j, i in enumerate(st):
                R[j, : n[j]] = rots[i]
                R[j, n[j]:] = np.eye(3)
            im, ok = orbit_targets(L0, torch.tensor(np.asarray(self.L1[df["xrd_row"]]), dtype=torch.float64),
                                   torch.tensor(R), torch.tensor(n))
            if "ang" in P:
                x = torch.tensor(np.concatenate([np.log1p(P["len"]), P["ang"] * ang0], 1))
                t = nearest_image(x, im, ok, L0)
                out[mode] = {"len": np.abs(P["len"] - np.expm1(t[:, :3].numpy())),
                             "ang": np.abs(P["ang"] - t[:, 3:].numpy() / ang0)}
            else:
                e = np.abs(np.expm1(im[..., :3].numpy()) - P["len"][:, None])
                k = np.where(ok.numpy(), (e**2).sum(-1), np.inf).argmin(1)
                out[mode] = {"len": e[np.arange(len(e)), k]}
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True, help="prediction CSVs (validation)")
    ap.add_argument("--data", default="configs/data/production_v2_subset.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sc = Scorer(a.data)
    rows = []
    for f in a.files:
        df = pd.read_csv(f)
        if "strain_a_pred" not in df or "strain_c_pred" not in df:
            print("skipped (no axis lengths):", f)
            continue
        E = sc.errors(df)
        name = Path(f).parent.name + ("" if Path(f).stem == "predictions_val" else ":" + Path(f).stem.replace("predictions_val_", ""))
        r = {"run": name, "n": len(df)}
        for mode in ("sym", "labelled", "near"):
            for g, e in E[mode].items():
                m = e.mean(1)
                r[f"{g}_mae_{mode}"] = round(float(m.mean()) * 1e6)
                if mode == "sym":
                    b = cluster_bootstrap(df.assign(_a=m), lambda d: d["_a"].mean(), n_boot=1000)
                    r[f"{g}_ci"] = f"[{b['ci_low'] * 1e6:.0f}, {b['ci_high'] * 1e6:.0f}]"
                    r[f"{g}_median"] = round(float(np.median(e)) * 1e6)
                if g == "len":
                    r[f"frac_0.1pct_{mode}"] = round(float((e.max(1) < 1e-3).mean()), 3)
        rows.append(r)
    t = pd.DataFrame(rows)
    print(t.set_index("run").T.to_string())
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()

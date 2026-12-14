#!/usr/bin/env python
"""Irreducible-error floor of ``strain_rms`` when only some axis strains are visible in the pattern.

Hypothesis tested (supported by the fit of pysimxrd's WPEM path to the real Production demo patterns): the
perturbed patterns were simulated with pysimxrd ``sim_model='WPEM'``, whose d-spacing formula is chosen from the
*undeformed* crystal system: cubic uses a only; hexagonal and tetragonal use a and c; the rhombohedral formula
(used for all trigonal space groups 143-167) uses a and alpha only; orthorhombic, monoclinic, triclinic use all.
Under that hypothesis any model can at best know the visible strains. The oracle below is given the visible
strains *exactly* (signed) and predicts E[strain_rms | visible strains] by k-NN regression fitted on the train
split of the same visibility class. Its validation MAE is a lower bound for every model on such data.
Labels only; no patterns are used. Writes outputs/observability/floor.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def wpem_system(sg: int) -> int:  # pysimxrd WPEMsim.space_group_to_crystal_system
    return 7 if sg <= 2 else 6 if sg <= 15 else 4 if sg <= 74 else 3 if sg <= 142 else 5 if sg <= 167 else 2 if sg <= 194 else 1


VISIBLE = {1: ["strain_a"], 5: ["strain_a"], 2: ["strain_a", "strain_c"], 3: ["strain_a", "strain_c"],
           4: ["strain_a", "strain_b", "strain_c"], 6: ["strain_a", "strain_b", "strain_c"],
           7: ["strain_a", "strain_b", "strain_c"]}
NAME = {1: "cubic", 2: "hexagonal", 3: "tetragonal", 4: "orthorhombic", 5: "trigonal(rhombohedral formula)",
        6: "monoclinic", 7: "triclinic"}


def main() -> None:
    meta = ROOT / "references/production_db_v1_metadata"
    st = pd.read_csv(meta / "structures.csv")
    sm = pd.read_csv(meta / "samples.csv").merge(st[["structure_index", "space_group_number"]], on="structure_index")
    sm["split"] = sm["split"].replace({"validation": "val"})
    sm["wsys"] = sm["space_group_number"].map(wpem_system)
    rng = np.random.default_rng(0)
    preds = np.full(len(sm), np.nan)
    for ws, cols in VISIBLE.items():
        tr = sm[(sm.wsys == ws) & (sm.split == "train")]
        for sp in ("val", "test"):
            te = sm[(sm.wsys == ws) & (sm.split == sp)]
            if te.empty:
                continue
            if len(cols) == 3:
                p = te["strain_rms"].to_numpy()  # fully visible: rms is a deterministic function
            else:
                knn = KNeighborsRegressor(n_neighbors=50, weights="distance").fit(tr[cols].to_numpy(), tr["strain_rms"])
                p = knn.predict(te[cols].to_numpy())
            preds[te.index] = p
    sm["oracle_pred"] = preds
    out = {"hypothesis": "perturbed patterns from pysimxrd WPEM: visible strains per crystal-system formula",
           "visible": {NAME[k]: v for k, v in VISIBLE.items()}}
    for sp in ("val", "test"):
        d = sm[sm.split == sp]
        err = (d.oracle_pred - d.strain_rms).abs()
        out[sp] = {"oracle_mae_floor": float(err.mean()), "oracle_rmse_floor": float(np.sqrt(((d.oracle_pred - d.strain_rms) ** 2).mean())),
                   "n": int(len(d)), "label_std": float(d.strain_rms.std()),
                   "train_mean_predictor_mae": float((d.strain_rms - sm[sm.split == "train"].strain_rms.mean()).abs().mean()),
                   "by_system": {NAME[k]: {"n": int((d.wsys == k).sum()), "mae": float(err[d.wsys == k].mean())}
                                 for k in sorted(d.wsys.unique())},
                   "frac_samples_partially_visible": float(d.wsys.isin([1, 2, 3, 5]).mean())}
    _ = rng
    (ROOT / "outputs/observability").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs/observability/floor.json").write_text(json.dumps(out, indent=1))
    sm[["xrd_row", "structure_index", "split", "wsys", "strain_rms", "oracle_pred"]].to_csv(
        ROOT / "outputs/observability/oracle_predictions.csv", index=False)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

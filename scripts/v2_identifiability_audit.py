"""Geometric audit for Production DB v2: label identifiability under crystal symmetry and Model H window coverage.

This is **geometry on the real Production DB v1 reference structures** (Bragg's law, lattice metric tensors, Laue
symmetry). It simulates no diffraction profiles and is **not** a Production DB v2 result. The v2 deformation
distribution is the one relayed by the generator's author (axial stretch: truncated Gaussian, sigma 0.03, bounds
+-0.05); the shear magnitude was not specified, so every quantity that needs it is computed for an explicitly
assumed value (``--shear-deg``) and labelled so.

  python scripts/v2_identifiability_audit.py --root "$SIMXRD_PRODUCTION_V1_ROOT" --out outputs/v2_audit

Part A (symmetry): a powder pattern depends on the deformed cell only through its metric tensor G, and two deformed
cells related by a rotation of the reference crystal's Laue group give the same pattern. Labels written in a fixed
axis order (six length/angle ratios) are therefore identifiable only up to that orbit.
Part B (windows): how far reflections move in Model H's coordinate e = d'/d - 1, how much symmetry-equivalent
reflections split, and how often a different reflection ends up nearest to a reference position.
The test split is not read for any model-facing quantity: only train/validation labels are used.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simxrd_ml.physics.reflections import cell_params, deform_metric, laue_rotations, metric, orbit  # noqa: E402

WAVELENGTH = 1.54184  # pymatgen CuKa, verified for the v1 ideal channel (PROGRESS.md R1)


def trunc_normal(rng, sigma, bound, size):
    x = rng.normal(0, sigma, size)
    bad = np.abs(x) > bound
    while bad.any():
        x[bad] = rng.normal(0, sigma, int(bad.sum()))
        bad = np.abs(x) > bound
    return x


def n_distinct(x: np.ndarray, tol: float) -> np.ndarray:
    """Number of distinct rows (within tol) among x[n, m, d], per n."""
    out = np.empty(len(x), int)
    for i, v in enumerate(x):
        out[i] = len(np.unique(np.round(v / tol).astype(np.int64), axis=0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--structures", default="data/production_v1_structures/structures.json.gz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-draws", type=int, default=20, help="v2-like deformations per structure")
    ap.add_argument("--shear-deg", type=float, default=1.0, help="ASSUMED std of cell-angle change (deg); v2 value unknown")
    ap.add_argument("--symprec", type=float, default=1e-3)
    ap.add_argument("--window", type=float, default=0.02, help="Model H strain half-window")
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(root / "structures.csv")
    sa = pd.read_csv(root / "samples.csv")
    sa = sa[sa["split"] != "test"]
    L0 = np.load(root / "lattice_before.npy", mmap_mode="r")
    raw = json.load(gzip.open(args.structures))
    rng = np.random.default_rng(args.seed)
    calc = XRDCalculator(wavelength=WAVELENGTH)
    axes = ["strain_a", "strain_b", "strain_c"]

    rows_sym, rows_v1, rows_win = [], [], []
    todo = st[st["split"] != "test"]
    if args.limit:
        todo = todo.iloc[: args.limit]
    for _, srow in todo.iterrows():
        si = int(srow["structure_index"])
        samp = sa[sa["structure_index"] == si]
        G0 = metric(np.asarray(L0[int(samp["xrd_row"].iloc[0])]))
        try:
            ref = SpacegroupAnalyzer(Structure.from_dict(raw[str(si)]), symprec=args.symprec).get_refined_structure()
        except Exception:  # noqa: BLE001
            continue
        Gr = metric(ref.lattice.matrix)
        if np.abs(Gr - G0).max() > 1e-3 * np.abs(G0).max():
            continue  # stored structure is not in the dataset's cell setting; skip rather than guess
        rots = laue_rotations(ref, args.symprec)
        G0 = Gr  # symmetry-exact reference metric in the dataset's cell setting (agrees with the stored one to 1e-3)
        if np.abs(orbit(G0[None], rots)[0] - G0).max() > 1e-6 * np.abs(G0).max():
            raise RuntimeError(f"structure {si}: symmetry operations do not preserve the reference metric")
        system = srow["crystal_system"]
        p0 = cell_params(G0)

        # ---- A1: real v1 labels. Images that stay on the v1 manifold (angles unchanged) are alternative labels.
        e_true = samp[axes].to_numpy()
        G1 = deform_metric(G0, e_true)  # v1 changes axis lengths only (angles verified unchanged)
        img = cell_params(orbit(G1, rots))  # (n, m, 6)
        eps_img = img[..., :3] / p0[:3] - 1
        on_manifold = np.abs(img[..., 3:] - p0[3:]).max(-1) < 1e-6
        for i in range(len(samp)):
            alt = eps_img[i][on_manifold[i]]
            alt = np.unique(np.round(alt, 9), axis=0)
            rows_v1.append(dict(structure_index=si, xrd_row=int(samp["xrd_row"].iloc[i]), split=samp["split"].iloc[i],
                                crystal_system=system, n_labels=len(alt),
                                floor_mean=float(np.abs(e_true[i] - alt.mean(0)).mean()),
                                floor_median=float(np.abs(e_true[i] - np.median(alt, 0)).mean())))

        # ---- A2: generic v2-like deformation (axial as relayed; angle change ASSUMED).
        eps = trunc_normal(rng, 0.03, 0.05, (args.n_draws, 3))
        dang = rng.normal(0, args.shear_deg, (args.n_draws, 3))
        Gd = deform_metric(G0, eps, dang)
        lab = cell_params(orbit(Gd, rots)) / p0  # six ratios, (n, m, 6)
        rows_sym.append(dict(
            structure_index=si, crystal_system=system, space_group=int(srow["space_group_number"]), n_rot=len(rots),
            orbit_six=float(n_distinct(lab, 1e-7).mean()),
            orbit_lengths=float(n_distinct(lab[..., :3], 1e-7).mean()),
            orbit_angles=float(n_distinct(lab[..., 3:], 1e-7).mean()),
            orbit_axial_only=float(n_distinct(cell_params(orbit(deform_metric(G0, eps), rots)) / p0, 1e-7).mean()),
            # spread of each ratio over the orbit: 0 means that target is identifiable as labelled
            **{f"spread_{k}": float((lab[..., j].max(1) - lab[..., j].min(1)).mean())
               for j, k in enumerate(("a", "b", "c", "alpha", "beta", "gamma"))}))

        # ---- B: reflections of the reference and where they go.
        pat = calc.get_pattern(ref, scaled=True, two_theta_range=(10.0, 79.98))
        fam_h, fam_peak, fam_int = [], [], []
        for k, (inten, hk) in enumerate(zip(pat.y, pat.hkls)):
            for f in hk:
                h = np.array(f["hkl"], float)
                h = h[[0, 1, 3]] if len(h) == 4 else h
                members = np.unique(np.round(h @ rots), axis=0)  # symmetry-equivalent reflections (Friedel pairs merged)
                fam_h.append(members)
                fam_peak += [k] * len(members)
                fam_int += [inten / len(hk)] * len(members)
        H = np.concatenate(fam_h)
        fam_peak, fam_int = np.array(fam_peak), np.array(fam_int)
        top = np.argsort(-pat.y)[: args.max_peaks]
        d0 = 1 / np.sqrt(np.einsum("ri,ij,rj->r", H, np.linalg.inv(G0), H))

        def displacement(Gs, H=H, d0=d0):
            dd = 1 / np.sqrt(np.einsum("ri,nij,rj->nr", H, np.linalg.inv(Gs), H))
            return dd / d0 - 1  # (n, reflections): e of every reflection relative to its own reference position

        def window_stats(Gs, tag, fam_peak=fam_peak, fam_int=fam_int, top=top, d0=d0):
            e = displacement(Gs)
            sel = np.isin(fam_peak, top)
            strong = (fam_int >= 1.0) | sel  # every member of the tracked peaks, plus other non-negligible reflections
            # position of every (strong) reflection in the strain coordinate of reference peak k
            d_peak = np.array([d0[fam_peak == k].mean() for k in top])
            d_new = d0 * (1 + e)
            wrong, split = [], []
            for n in range(len(Gs)):
                rel = d_new[n][None, strong] / d_peak[:, None] - 1  # (K, strong reflections)
                nearest = np.abs(rel).argmin(1)
                wrong.append(fam_peak[strong][nearest] != top)
                split.append([np.ptp(e[n][fam_peak == k]) for k in top])
            return {f"{tag}_out_of_window": float((np.abs(e[:, sel]) > args.window).mean()),
                    f"{tag}_abs_e_p50": float(np.median(np.abs(e[:, sel]))),
                    f"{tag}_abs_e_p95": float(np.quantile(np.abs(e[:, sel]), 0.95)),
                    f"{tag}_nearest_is_other": float(np.mean(wrong)),
                    f"{tag}_split_p50": float(np.median(split)), f"{tag}_split_p95": float(np.quantile(split, 0.95))}

        rows_win.append(dict(structure_index=si, crystal_system=system, n_reflections=int(len(pat.x)),
                             n_top=int(len(top)), **window_stats(G1, "v1"), **window_stats(deform_metric(G0, eps), "v2axial"),
                             **window_stats(Gd, "v2axial_shear")))

    sym, v1, win = pd.DataFrame(rows_sym), pd.DataFrame(rows_v1), pd.DataFrame(rows_win)
    sym.to_csv(out / "symmetry_orbits.csv", index=False)
    v1.to_csv(out / "v1_label_ambiguity.csv", index=False)
    win.to_csv(out / "window_coverage.csv", index=False)

    lam = WAVELENGTH
    scherrer = [dict(size_nm=L, two_theta=tt, fwhm_deg=float(np.degrees(0.9 * lam / (10 * L * np.cos(np.radians(tt / 2))))),
                     fwhm_strain=float(0.9 * lam / (10 * L * np.cos(np.radians(tt / 2))) / (2 * np.tan(np.radians(tt / 2)))))
                for L in (8, 20, 50) for tt in (20, 40, 60, 80)]
    num = lambda df: df.select_dtypes("number").drop(columns=["structure_index"], errors="ignore")  # noqa: E731
    summary = dict(
        provenance="geometry on Production DB v1 reference structures (train+validation); not a v2 result",
        assumptions=dict(axial="truncated normal sigma 0.03 bounds 0.05 (relayed)", shear_deg_std_ASSUMED=args.shear_deg,
                         scherrer_K=0.9, wavelength=lam, window=args.window, max_peaks=args.max_peaks),
        structures_used=int(len(sym)), structures_considered=int(len(todo)),
        symmetry_by_system=num(sym).groupby(sym["crystal_system"]).mean().round(5).to_dict("index"),
        v1_label_ambiguity_by_system_val=(v1[v1["split"] == "val"].groupby("crystal_system")
                                          [["n_labels", "floor_mean", "floor_median"]].mean().to_dict("index")
                                          if (v1["split"] == "val").any() else
                                          v1[v1["split"] == "validation"].groupby("crystal_system")
                                          [["n_labels", "floor_mean", "floor_median"]].mean().to_dict("index")),
        v1_label_ambiguity_val_overall=v1[v1["split"].isin(["val", "validation"])][["n_labels", "floor_mean", "floor_median"]]
        .mean().to_dict(),
        window_by_system=num(win).groupby(win["crystal_system"]).mean().round(5).to_dict("index"),
        window_overall=num(win).mean().round(5).to_dict(),
        scherrer=scherrer)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("structures_used", "structures_considered", "v1_label_ambiguity_val_overall",
                                               "window_overall")}, indent=1))


if __name__ == "__main__":
    main()

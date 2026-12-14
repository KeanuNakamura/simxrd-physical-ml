#!/usr/bin/env python
"""Cell proposal network + physics refinement on real Production DB v2 subset patterns (validation or train split).

The network (``models/v2_proposer.py``) proposes a cell, ``physics/refine_v2.py`` refines it against the whole pattern.
Several starts per pattern are drawn from the network's own posterior; the one with the best marginal likelihood wins, which
needs no label. Writes predictions (physical units), refinement parameters with covariances, and a metrics file.

  python scripts/v2_propose_refine.py --checkpoint outputs/v2/proposer/p1/best.pt --out outputs/v2/refined/p1 --starts 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")
sys.path.append(str(Path(__file__).resolve().parent))  # sibling script; appended, so nothing in scripts/ shadows the stdlib

import numpy as np  # noqa: E402
import torch  # noqa: E402
from v2_train_proposer import RealSplit  # noqa: E402

from simxrd_ml.models.v2_proposer import CellProposer, nearest_image, orbit_targets  # noqa: E402
from simxrd_ml.physics.cell_modes import alternative_axes, metric_of, modes, reindex  # noqa: E402
from simxrd_ml.physics.refine_v2 import PARAMS, PRIOR_MEAN, PRIOR_SD, V2Refiner  # noqa: E402
from simxrd_ml.simulation import v2_torch as vt  # noqa: E402
from simxrd_ml.utils.config import load_config  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json  # noqa: E402

NAMES = ("strain_a", "strain_b", "strain_c", "dratio_alpha", "dratio_beta", "dratio_gamma")


# parameter groups that can be given as known, with their positions in PARAMS
KNOWN = {"size": (7,), "thermal": (8,), "zero_shift": (6,), "instrument": (9, 10, 11), "angles": (3, 4, 5), "length_c": (2,)}


def true_parameters(R: RealSplit, sel: torch.Tensor) -> torch.Tensor:
    """Generation parameters in the order of PARAMS (labels: for scoring and for ``--known`` only)."""
    f = R.frame.iloc[sel.cpu().numpy()]
    L0 = R.bank.lattice[R.idx[sel]]
    cell = vt.cell_parameters(R.L1[sel]) - vt.cell_parameters(L0)
    ln = torch.log(vt.cell_parameters(R.L1[sel])[:, :3] / vt.cell_parameters(L0)[:, :3])
    rest = np.stack([f["zero_shift_deg"], np.log(f["grain_size_nm"]), f["thermal_displacement_A"],
                     f["detector_sample_distance"], f["slit_half_height"], f["sample_half_height"]], 1)
    return torch.cat([ln, cell[:, 3:], torch.tensor(rest, dtype=torch.float64, device=ln.device)], 1)


def metrics(x: torch.Tensor, t: torch.Tensor, cov: torch.Tensor) -> dict:
    e = (x[:, :6].double() - t).abs()
    z = e / torch.diagonal(cov, dim1=1, dim2=2)[:, :6].double().clamp_min(1e-18).sqrt()
    return {"len_mae_1e-6": float(e[:, :3].mean()) * 1e6, "len_median_1e-6": float(e[:, :3].median()) * 1e6,
            "angle_mae_mrad": float(e[:, 3:].mean()) * 1e3, "angle_median_mrad": float(e[:, 3:].median()) * 1e3,
            "all_lengths_within_0.3pct": float((e[:, :3].amax(1) < 3e-3).float().mean()),
            "all_lengths_within_0.1pct": float((e[:, :3].amax(1) < 1e-3).float().mean()),
            "coverage_1sd_len": float((z[:, :3] < 1).float().mean()), "coverage_2sd_len": float((z[:, :3] < 2).float().mean()),
            "coverage_1sd_ang": float((z[:, 3:] < 1).float().mean()), "coverage_2sd_ang": float((z[:, 3:] < 2).float().mean())}


def exact_rotations(R: RealSplit, idn: np.ndarray) -> dict[int, np.ndarray]:
    return {i: R.rots[i, : int(R.n_rots[i])].cpu().numpy().astype(float) for i in np.unique(idn)}


def search(R: RealSplit, ref: V2Refiner, sel, th0, Lc, pm, ps, noise, *, starts, max_starts, spread, chi2_ok, iters,
           batch) -> tuple[dict, list]:
    """All fits of the patterns ``sel``: start 0 from the network mean, further starts from its posterior (wider in every
    round, only for patterns that still fit badly), then every near-equivalent axis assignment of the best solution."""
    n, dev = len(sel), th0.device
    raw = torch.tensor(R.raw[sel.cpu().numpy()], device=dev)
    lim = 2 * torch.tensor(PRIOR_SD[:7], device=dev)
    inf = torch.full((n,), float("inf"), device=dev)
    r = {"theta": th0.clone(), "cov": torch.zeros(n, th0.shape[1], th0.shape[1], device=dev), "objective": inf,
         "chi2": inf.clone(), "win": torch.zeros(n, device=dev), "n_starts": torch.zeros(n, device=dev)}
    fits: list[list] = [[] for _ in range(n)]  # every fit of every pattern: (theta, cov, objective, chi2)

    def fit_and_store(q, t):
        f = ref.fit(raw[q], R.idx[sel[q]], t, iters=iters, prior_mean=pm[q], prior_sd=ps[q])
        r["n_starts"].index_add_(0, q, torch.ones(len(q), device=dev))
        th, cov, obj, chi = (x.cpu().numpy() for x in (f.theta, f.cov, f.objective, f.chi2))
        for i, a in enumerate(q.tolist()):
            fits[a].append((th[i], cov[i], obj[i], chi[i]))
        return f

    todo = torch.arange(n, device=dev)
    for s in range(max_starts):
        widen = spread * 1.35 ** max(0, s - starts)
        for q in todo.split(batch):
            t = th0[q].clone()
            if s:
                step = widen * (Lc[q] @ noise[q, s, :, None])[..., 0]
                t[:, :7] += torch.maximum(torch.minimum(step, lim), -lim)
            f = fit_and_store(q, t)
            w = f.objective < r["objective"][q]
            for k, v in (("theta", f.theta), ("cov", f.cov), ("objective", f.objective), ("chi2", f.chi2),
                         ("win", torch.full((len(q),), float(s), device=dev))):
                r[k][q] = torch.where(w.view(-1, *[1] * (v.ndim - 1)), v, r[k][q])
        if s == 0:
            r["first"], r["first_cov"] = r["theta"].clone(), r["cov"].clone()
        if s + 1 >= starts:
            todo = torch.nonzero(r["chi2"] > chi2_ok)[:, 0]  # chi2 is computed from the pattern alone
        if len(todo) == 0:
            break
    idn = R.idx[sel].cpu().numpy()
    exact = exact_rotations(R, idn)
    alt = {i: alternative_axes(R.bank.lattice[i].cpu().numpy(), exact[i]) for i in np.unique(idn)}
    best, jobs = r["theta"].cpu().numpy().astype(float), []
    for a in range(n):
        for A in alt[idn[a]][1:]:
            t = best[a].copy()
            t[:6] = reindex(R.bank.lattice[idn[a]].cpu().numpy(), best[a, :6], A)
            jobs.append((a, t))
    jobs.sort(key=lambda j: int(R.bank.count[idn[j[0]]]))  # similar reflection counts together
    for k in range(0, len(jobs), batch):
        q = torch.tensor([a for a, _ in jobs[k:k + batch]], device=dev)
        fit_and_store(q, torch.tensor(np.stack([t for _, t in jobs[k:k + batch]]), dtype=torch.float32, device=dev))
    return r, fits


_W: dict = {}


def _worker_init(data: str, split: str, bands: int, opt: dict) -> None:
    torch.set_num_threads(1)
    R = RealSplit(load_config(data, []), split, torch.device("cpu"), bands)
    _W.update(R=R, ref=V2Refiner(R.sim), opt=opt)


def _worker_run(job):
    i, task = job
    return i, search(_W["R"], _W["ref"], **task, **_W["opt"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="configs/data/production_v2_subset.yaml")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--starts", type=int, default=2, help="starts for every pattern (the first is the network mean)")
    ap.add_argument("--max-starts", type=int, default=16, help="further starts while chi2 stays above --chi2-ok")
    ap.add_argument("--chi2-ok", type=float, default=1.3)
    ap.add_argument("--spread", type=float, default=1.5, help="inflation of the proposal sd for the extra starts")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--bands", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0,
                    help="refine in N CPU processes (one core each) instead of on the GPU; the network still runs on the GPU")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th pattern (development)")
    ap.add_argument("--start-at-truth", action="store_true",
                    help="reference only: start at the true cell (labels!) to measure what the patterns allow")
    ap.add_argument("--known", nargs="*", default=[], choices=sorted(KNOWN),
                    help="conditional inference: parameters given to the method at their true value")
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    model = CellProposer(ck["args"]["tokens"], ck["args"]["width"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    R = RealSplit(load_config(args.data, []), args.split, dev, args.bands)
    import pandas as pd

    sel = torch.arange(0, len(R.y), args.stride, device=dev)
    n = len(sel)
    t0 = time.time()
    prop, pcov, th0 = [], [], []
    truth = true_parameters(R, sel)
    pm = torch.tensor(PRIOR_MEAN, dtype=torch.float64, device=dev).repeat(n, 1)
    ps = torch.tensor(PRIOR_SD, dtype=torch.float64, device=dev).repeat(n, 1)
    for name in args.known:
        for j in KNOWN[name]:
            pm[:, j], ps[:, j] = truth[:, j], ps[:, j] * 1e-3
    for q in torch.arange(n, device=dev).split(128):
        b = sel[q]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(R.y[b], R.idx[b], R.sim, prior_mean=pm[q, :7], prior_sd=ps[q, :7])[-1]
        th = pm[q].float().clone()
        th[:, :7] = o["x"].float()
        if "size" not in args.known:
            th[:, 7] = o["ln_size"].float()
        if "thermal" not in args.known:
            th[:, 8] = o["thermal"].float()
        prop.append(o["x"])
        pcov.append(o["cov"])
        th0.append(th)
    prop, pcov, th0 = torch.cat(prop), torch.cat(pcov), torch.cat(th0)
    Lc = torch.linalg.cholesky(pcov + 1e-12 * torch.eye(7, dtype=torch.float64, device=dev)).float()
    if args.start_at_truth:
        th0 = pm.float().clone()
        th0[:, :6] = truth[:, :6].float()
        args.starts = args.max_starts = 1
    noise = torch.randn((n, args.max_starts, 7), generator=torch.Generator().manual_seed(0))  # one draw per pattern and start
    task = {"sel": sel, "th0": th0, "Lc": Lc, "pm": pm.float(), "ps": ps.float(), "noise": noise}
    opt = {k: getattr(args, k) for k in ("starts", "max_starts", "spread", "chi2_ok", "iters", "batch")}
    if args.workers:
        import torch.multiprocessing as mp

        task = {k: v.cpu() for k, v in task.items()}
        order = torch.argsort(R.bank.count[R.idx[sel]].cpu(), descending=True)  # similar sizes together, slow ones first
        parts = [q for q in order.split(args.batch)]
        with mp.get_context("spawn").Pool(args.workers, _worker_init, (args.data, args.split, args.bands, opt)) as pool:
            done = list(pool.imap_unordered(_worker_run, [(i, {k: v[q] for k, v in task.items()}) for i, q in enumerate(parts)]))
        done = [x for _, x in sorted(done, key=lambda d: d[0])]
        back = torch.argsort(order)
        r = {k: torch.cat([d[0][k] for d in done])[back].to(dev) for k in done[0][0]}
        fits = [f for d in done for f in d[1]]
        fits = [fits[i] for i in back.tolist()]
    else:
        r, fits = search(R, V2Refiner(R.sim), **{k: v.to(dev) for k, v in task.items()}, **opt)
        torch.cuda.synchronize()
    sec = time.time() - t0
    r["prop"], r["prop_cov"] = prop, pcov
    L0n, idn = R.bank.lattice[R.idx[sel]].cpu().numpy(), R.idx[sel].cpu().numpy()
    exact = exact_rotations(R, idn)
    # distinct solutions with probabilities
    top = torch.zeros(n, dtype=torch.long)
    mode_rows, p_top, n_modes = [], np.zeros(n), np.zeros(n, int)
    F = []
    for a in range(n):
        T, C, obj, X = (np.stack([f[j] for f in fits[a]]).astype(float) for j in range(4))
        k, p = modes(L0n[a], exact[idn[a]], T, C, obj)
        top[a], p_top[a], n_modes[a] = int(k[0]), p[0], int((p > 0.01).sum())
        F.append((T, C, obj, X))
        mode_rows += [(a, m, float(q), *T[j], float(obj[j]), float(X[j])) for m, (j, q) in enumerate(zip(k[:8], p[:8])) if q > 1e-3]
    for j, k in enumerate(("theta", "cov", "objective", "chi2")):
        r[k] = torch.tensor(np.stack([F[a][j][top[a]] for a in range(n)]), dtype=torch.float32, device=dev)
    L0, idx = R.bank.lattice[R.idx[sel]], R.idx[sel]
    im, ok = orbit_targets(L0, R.L1[sel], R.rots[idx], R.n_rots[idx])
    tgt = {k: nearest_image(r[k][:, :7].double(), im, ok, L0) for k in ("prop", "first", "theta")}
    rep = {"checkpoint": args.checkpoint, "checkpoint_step": ck["step"], "split": args.split, "n_patterns": len(sel),
           "n_structures": int(idx.unique().numel()), "data": "Production DB v2 subset (real), symmetry-aware errors",
           "starts": args.starts, "max_starts": args.max_starts, "iters": args.iters, "spread": args.spread, "known_parameters": args.known,
           "started_at_truth": args.start_at_truth,
           "chi2_ok": args.chi2_ok, "refinement_device": f"cpu, {args.workers} processes" if args.workers else "cuda", "mean_starts_used": float(r["n_starts"].mean()), "seconds_per_pattern": sec / len(sel),
           "proposal": metrics(r["prop"], tgt["prop"], r["prop_cov"]),
           "refined_single_start": metrics(r["first"], tgt["first"], r["first_cov"]),
           "refined": metrics(r["theta"], tgt["theta"], r["cov"]),
           "chi2_percentiles_5_50_95": np.percentile(r["chi2"].cpu().numpy(), [5, 50, 95]).tolist()}
    # probabilistic output: is the top solution the true cell, and how often is the true cell among the listed ones?
    G1 = torch.einsum("bij,bkj->bik", R.L1[sel], R.L1[sel]).cpu().numpy()
    M = np.array([m[:9] for m in mode_rows])
    Li = np.linalg.inv(L0n)
    dist = np.array([min(np.sqrt(((0.5 * Li[a] @ (S.T @ G1[a] @ S - metric_of(L0n[a], M[j, 3:9])) @ Li[a].T) ** 2).sum())
                         for S in exact[idn[a]]) for j, a in enumerate(M[:, 0].astype(int))])
    hit = dist < 3e-3  # strain-tensor error (Frobenius norm) below 0.3 %
    a_, m_ = M[:, 0].astype(int), M[:, 1].astype(int)
    ok1 = np.zeros(n, bool)
    ok1[a_[(m_ == 0) & hit]] = True
    okk = np.zeros(n, bool)
    okk[a_[hit]] = True
    rep["solutions"] = {
        "definition": "true cell found = strain-tensor error < 0.3 % (Frobenius norm), exact symmetry only",
        "top_solution_correct": float(ok1.mean()), "true_cell_among_listed": float(okk.mean()),
        "patterns_with_several_solutions_p>1%": float((n_modes > 1).mean()),
        "reliability": [{"p_range": [lo, hi], "patterns": int(q.sum()), "mean_p": float(p_top[q].mean()),
                         "fraction_correct": float(ok1[q].mean())}
                        for lo, hi in ((0, .6), (.6, .8), (.8, .95), (.95, .999), (.999, 1.001))
                        if (q := (p_top >= lo) & (p_top < hi)).any()]}
    nuis = {}
    for j, name, tr in ((7, "size_nm", torch.exp), (8, "thermal_displacement_A", None), (6, "zero_shift_deg", None)):
        p, t = r["theta"][:, j].double(), truth[:, j]
        z = ((p - t).abs() / r["cov"][:, j, j].double().clamp_min(1e-18).sqrt())
        p, t = (p, t) if tr is None else (tr(p), tr(t))
        nuis[name] = {"mae": float((p - t).abs().mean()), "median_abs_error": float((p - t).abs().median()),
                      "median_relative_error": float(((p - t).abs() / t.abs().clamp_min(1e-9)).median()),
                      "r2": float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum()),
                      "mae_constant": float((t - t.median()).abs().mean()), "coverage_1sd": float((z < 1).double().mean())}
    nuis["zero_shift_deg"].pop("median_relative_error")  # the shift can be zero
    rep["other_parameters"] = nuis
    good = r["chi2"] <= args.chi2_ok  # label-free quality flag
    rep["refined_accepted_by_chi2"] = {"fraction": float(good.float().mean()),
                                     **metrics(r["theta"][good], tgt["theta"][good], r["cov"][good])}
    ang0 = vt.cell_parameters(L0)[:, 3:]
    fr = R.frame.iloc[sel.cpu().numpy()].reset_index(drop=True)
    to_r = lambda v: torch.cat([torch.expm1(v[:, :3].double()), v[:, 3:6].double() / ang0], 1).cpu().numpy()  # noqa: E731
    df = fr[["xrd_row", "structure_index", "crystal_system", "split"]].copy()
    P, T = to_r(r["theta"]), to_r(tgt["theta"])
    S = torch.diagonal(r["cov"], dim1=1, dim2=2).sqrt().double()
    S = torch.cat([S[:, :3] * torch.exp(r["theta"][:, :3].double()), S[:, 3:6] / ang0], 1).cpu().numpy()
    for j, c in enumerate(NAMES):
        df[f"{c}_pred"], df[f"{c}_true"], df[f"{c}_label"], df[f"{c}_sd"] = P[:, j], T[:, j], fr[c].to_numpy(), S[:, j]
    df["size_nm_pred"], df["thermal_A_pred"] = torch.exp(r["theta"][:, 7]).cpu().numpy(), r["theta"][:, 8].cpu().numpy()
    df["solution_probability"], df["n_solutions"] = p_top, n_modes
    pd.DataFrame(mode_rows, columns=["row", "solution", "probability", *PARAMS, "objective", "chi2"]).assign(
        xrd_row=lambda m: df["xrd_row"].to_numpy()[m["row"]]).drop(columns="row").to_csv(out / f"solutions_{args.split}.csv", index=False)
    df["size_nm_label"], df["thermal_A_label"] = torch.exp(truth[:, 7]).cpu().numpy(), truth[:, 8].cpu().numpy()
    df["zero_shift_deg_label"] = truth[:, 6].cpu().numpy()
    df["zero_shift_deg_pred"], df["chi2"] = r["theta"][:, 6].cpu().numpy(), r["chi2"].cpu().numpy()
    df.to_csv(out / f"predictions_{args.split}.csv", index=False)
    torch.save({k: v.cpu() for k, v in r.items()}, out / f"fits_{args.split}.pt")
    atomic_write_json(out / f"metrics_{args.split}.json", rep)
    print(json.dumps(rep, indent=1))
    print(pd.DataFrame({"crystal_system": df["crystal_system"], "len": np.abs(P[:, :3] - T[:, :3]).mean(1) * 1e6})
          .groupby("crystal_system")["len"].agg(["mean", "median", "count"]).round(0).to_string())


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Train the v2 cell proposer on patterns simulated on the fly, validated on REAL v2 subset patterns (validation split).

Training data: the crystal pool of ``scripts/build_v2_structure_pool.py`` (evaluation ids and compositions excluded) with
parameters drawn from the v2 generation config; every pattern is new. Selection: the validation split of the v2 subset.
The test split is never read.

  python scripts/v2_train_proposer.py --out outputs/v2/proposer/p1 --steps 40000
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.data.production_v2 import open_dataset  # noqa: E402
from simxrd_ml.models.v2_proposer import (  # noqa: E402
    CellProposer,
    nearest_image,
    orbit_targets,
    preprocess,
    proposer_loss,
)
from simxrd_ml.physics.reflections import laue_rotations_of_cell  # noqa: E402
from simxrd_ml.simulation import v2_torch as vt  # noqa: E402
from simxrd_ml.simulation.v2_crystal import CrystalFactors, crystal_factors  # noqa: E402
from simxrd_ml.utils.config import load_config  # noqa: E402
from simxrd_ml.utils.io import atomic_write_json  # noqa: E402


def load_pool(path: Path, device, limit: int | None = None):
    """Crystal bank plus the rotations that define equivalent training targets. These are the *loose* ones (0.1 A): axes of
    an almost symmetric crystal cannot be told apart from the pattern, so the network is not asked to. Which of the
    near-equivalent cells fits best is decided later by the refinement; evaluation uses exact symmetry only."""
    z = np.load(path / "pool.npz")
    n = z["count"]
    o = np.concatenate([[0], np.cumsum(n)])
    # the file is ordered by material id (old ids are more symmetric), so a smaller pool is a random, nested subset
    sel = np.arange(len(n)) if limit is None else np.sort(np.random.default_rng(0).permutation(len(n))[:limit])
    hkl, G, lat, Z, ab = (z[k] for k in ("hkl", "G", "lattice", "Z", "ab"))
    bank = vt.CrystalBank([CrystalFactors(lat[i], hkl[o[i]:o[i + 1]], G[o[i]:o[i + 1]], Z[i], ab[i]) for i in sel], device)
    return bank, torch.tensor(z["rots_loose"][sel], device=device), torch.tensor(z["n_rots_loose"][sel], device=device)


class RealSplit:
    """Real v2 subset patterns of one split with their reference crystals on the device."""

    def __init__(self, cfg: dict, split: str, device, n_bands: int):
        if split == "test":
            raise ValueError("the test split is sealed (PROGRESS.md 6.1)")
        d = open_dataset(cfg["data"])
        cells = d.conventional_cells()
        self.bank = vt.CrystalBank([crystal_factors(c["lattice"], c["frac"], c["numbers"], max_reflections=4000)
                                    for c in cells.values()], device)
        rots = [laue_rotations_of_cell(c["lattice"], c["frac"], c["numbers"]) for c in cells.values()]
        R = np.zeros((len(rots), 24, 3, 3), np.int8)
        for i, r in enumerate(rots):
            R[i] = r[0]
            R[i, : len(r)] = r
        self.rots, self.n_rots = torch.tensor(R, device=device), torch.tensor([len(r) for r in rots], device=device)
        self.sim = vt.V2Simulator(self.bank, n_bands)
        self.frame = d.samples[d.samples["split"] == split].reset_index(drop=True)
        rows = self.frame["xrd_row"].to_numpy()
        self.raw = np.asarray(d.perturbed[rows], np.float32)
        self.y = preprocess(torch.tensor(self.raw, device=device))
        self.idx = torch.tensor(self.frame["structure_index"].to_numpy(), device=device)
        self.L1 = torch.tensor(np.asarray(d._array("lattice_after.npy")[rows]), device=device)


class SimulatedSource:
    """Endless simulated training batches from a crystal pool."""

    def __init__(self, pool: Path, limit, n_bands: int, seed: int, device):
        self.bank, self.rots, self.n_rots = load_pool(pool, device, limit)
        self.sim = vt.V2Simulator(self.bank, n_bands)
        self.sampler = vt.V2Sampler(self.sim, seed)
        self.gen = self.sampler.gen
        self.label = f"simulated (v2_torch), {len(self.bank)} crystals, no Production patterns"

    def batch(self, n: int) -> dict:
        idx = torch.randint(0, len(self.bank), (n,), device=self.sim.device, generator=self.gen)
        d = self.sampler.draw(idx)
        return {"y": preprocess(self.sampler.patterns(d, holes=False), holes=False), "idx": idx, "lattice": d["lattice"],
                "zero": d["shift_bins"] * vt.STEP, "ln_size": torch.log(d["size_nm"]), "thermal": d["thermal_A"]}


class RealSource(RealSplit):
    """The real patterns of the subset's train split (what a model sees that is trained on the subset alone)."""

    def __init__(self, cfg: dict, n_bands: int, seed: int, device):
        super().__init__(cfg, "train", device, n_bands)
        cells = open_dataset(cfg["data"]).conventional_cells()
        for i, c in cells.items():  # same near-symmetric targets as the simulated pool
            r = laue_rotations_of_cell(c["lattice"], c["frac"], c["numbers"], symprec=0.1)
            G = c["lattice"] @ c["lattice"].T
            r = r[np.abs(np.einsum("mji,jk,mkl->mil", r, G, r) - G).max((1, 2)) < 0.02 * np.abs(G).max()]
            if int(self.n_rots[i]) <= len(r) <= 24:
                self.rots[i, : len(r)] = torch.tensor(r.astype(np.int8), device=device)
                self.n_rots[i] = len(r)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        t = {k: torch.tensor(self.frame[c].to_numpy(), device=device) for k, c in
             (("zero", "zero_shift_deg"), ("size", "grain_size_nm"), ("thermal", "thermal_displacement_A"))}
        self.t = {"zero": t["zero"], "ln_size": torch.log(t["size"]).float(), "thermal": t["thermal"].float()}
        self.label = f"real v2 subset, train split: {self.frame['structure_index'].nunique()} structures, {len(self.y)} patterns"

    def batch(self, n: int) -> dict:
        k = torch.randint(0, len(self.y), (n,), device=self.y.device, generator=self.gen)
        return {"y": self.y[k], "idx": self.idx[k], "lattice": self.L1[k], **{a: v[k] for a, v in self.t.items()}}


@torch.no_grad()
def evaluate(model, R: RealSplit, bs: int = 128) -> tuple[dict, pd.DataFrame, dict]:
    model.eval()
    xs, covs, sz, thm = [], [], [], []
    for i in range(0, len(R.y), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(R.y[i:i + bs], R.idx[i:i + bs], R.sim)
        xs.append(torch.stack([q["x"] for q in o], 1))
        covs.append(o[-1]["cov"])
        sz.append(o[-1]["ln_size"])
        thm.append(o[-1]["thermal"])
    x, cov = torch.cat(xs), torch.cat(covs)
    L0 = R.bank.lattice[R.idx]
    im, ok = orbit_targets(L0, R.L1, R.rots[R.idx], R.n_rots[R.idx])
    res = {}
    for s in range(x.shape[1]):
        t = nearest_image(x[:, s], im, ok, L0)
        e = (x[:, s, :6] - t).abs()
        res[f"len_mae_{s}"] = float(e[:, :3].mean()) * 1e6
    res["len_median"] = float(e[:, :3].median()) * 1e6
    res["ang_mrad"] = float(e[:, 3:].mean()) * 1e3
    res["within_0.3pct"] = float((e[:, :3].amax(1) < 3e-3).float().mean())
    res["within_0.1pct"] = float((e[:, :3].amax(1) < 1e-3).float().mean())
    z = ((x[:, -1, :6] - t) / torch.diagonal(cov, dim1=1, dim2=2)[:, :6].sqrt()).abs()
    res["coverage_1sd"] = float((z[:, :3] < 1).float().mean())
    df = R.frame[["xrd_row", "structure_index", "crystal_system", "split"]].copy()
    ang0 = vt.cell_parameters(L0)[:, 3:]
    to_r = lambda v: torch.cat([torch.expm1(v[:, :3]), v[:, 3:6] / ang0], 1).cpu().numpy()  # noqa: E731
    P, T = to_r(x[:, -1]), to_r(t)
    for j, c in enumerate(("strain_a", "strain_b", "strain_c", "dratio_alpha", "dratio_beta", "dratio_gamma")):
        df[f"{c}_pred"], df[f"{c}_true"], df[f"{c}_label"] = P[:, j], T[:, j], R.frame[c].to_numpy()
    model.train()
    return res, df, {"x": x[:, -1].cpu(), "cov": cov.cpu(), "ln_size": torch.cat(sz).float().cpu(),
                     "thermal": torch.cat(thm).float().cpu(), "xrd_row": R.frame["xrd_row"].to_numpy()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default="data/v2_sim_pool")
    ap.add_argument("--pool-limit", type=int, default=None, help="random subset of N crystals (data-efficiency runs)")
    ap.add_argument("--real-train", action="store_true", help="train on the real train split of the subset instead")
    ap.add_argument("--data", default="configs/data/production_v2_subset.yaml")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=160)
    ap.add_argument("--bands", type=int, default=24)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    out = Path(args.out)
    if out.exists() and not args.resume:
        sys.exit(f"{out} exists; use --resume")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.data, [])
    src = RealSource(cfg, args.bands, args.seed, dev) if args.real_train else SimulatedSource(
        Path(args.pool), args.pool_limit, args.bands, args.seed, dev)
    val = RealSplit(cfg, "val", dev, args.bands)
    model = CellProposer(args.tokens, args.width).to(dev)
    ema = copy.deepcopy(model).eval()
    if not args.no_compile:
        for st in model.stages:
            st.net.compile()  # in place: parameter names stay the same
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    step, best, hist = 0, math.inf, []
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best, hist = ck["step"], ck["best"], ck["hist"]
        src.gen.manual_seed(args.seed + step)
    n_par = sum(p.numel() for p in model.parameters())
    atomic_write_json(out / "config.json", {"args": vars(args), "parameters": n_par, "training_data": src.label,
                                            "selection": "v2 subset validation split (48 structures, real patterns)"})
    print(f"{n_par} parameters; training: {src.label}; validation: {len(val.y)} real patterns", flush=True)
    t0, acc = time.time(), {}
    while step < args.steps:
        b = src.batch(args.batch)
        L0 = src.bank.lattice[b["idx"]]
        with torch.no_grad():
            im, ok = orbit_targets(L0, b["lattice"], src.rots[b["idx"]], src.n_rots[b["idx"]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(b["y"], b["idx"], src.sim)
        loss, log = proposer_loss(o, im, ok, b["zero"], b["ln_size"], b["thermal"], model.sd, L0,
                                  [st.half for st in model.stages])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        sched.step()
        step += 1
        with torch.no_grad():
            m = min(0.999, (step + 1) / (step + 20))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - m)
        for k, v in {**log, "loss": float(loss.detach())}.items():
            acc.setdefault(k, []).append(v)
        if step % args.eval_every == 0 or step == args.steps:
            r, df, raw = evaluate(ema, val)
            rec = {"step": step, "seconds": time.time() - t0, **{k: float(np.mean(v)) for k, v in acc.items()}, **r}
            acc = {}
            hist.append(rec)
            pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
            if r["len_mae_2"] < best:
                best = r["len_mae_2"]
                torch.save({"model": ema.state_dict(), "step": step, "args": vars(args), "val": r}, out / "best.pt")
                df.to_csv(out / "predictions_val.csv", index=False)
                torch.save(raw, out / "proposals_val.pt")
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "best": best, "hist": hist}, out / "last.pt")
            print(json.dumps({k: (round(v, 5) if abs(v) < 10 else round(v)) for k, v in rec.items()}), flush=True)


if __name__ == "__main__":
    main()

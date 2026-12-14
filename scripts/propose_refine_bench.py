#!/usr/bin/env python
"""Accuracy, robustness, throughput and memory of: a trained indexed-reflection model (proposal), local physics
refinement started from its estimate (propose-then-refine), and the full physics refinement (coarse search).

All methods see the *same* validation patterns with one measured-side corruption at a time
(``simxrd_ml.data.corruptions``); labels are unchanged and nothing is fitted here. The full refinement is slow, so it
runs on a fixed subset (``--full-every K``: samples with ``sample_in_structure % K == 0``) and for ``--full-cases``.
Errors are symmetry-aware: against the nearest symmetry-equivalent description of the labelled axis strains.

  python scripts/propose_refine_bench.py --run outputs/prod_v1n/n12_Hhkl_lsq_s0 --out outputs/prod_v1/propose_refine_bench

Writes ``samples.csv`` (one row per case, method, sample), ``summary.csv`` and ``summary.md``. Validation split
only; the test split is never read. Timings include the per-sample Python loop of the refinement (batch size 1) and
are measured on whatever else the GPU is running (recorded in ``summary.json``).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.data.corruptions import apply_corruption  # noqa: E402
from simxrd_ml.data.paired import make_loader  # noqa: E402
from simxrd_ml.models.registry import build_model  # noqa: E402
from simxrd_ml.physics.refine import DEFAULTS, STEP, calibrate_profile, refine  # noqa: E402
from simxrd_ml.physics.reflections import load_reference_crystals, orbit_cells  # noqa: E402
from simxrd_ml.training.trainer import _load_trainable, build_data, to_device  # noqa: E402
from simxrd_ml.utils.io import read_json  # noqa: E402

SUITE = [("clean", 0.0), ("noise", 0.5), ("noise", 1.0), ("noise", 2.0), ("poisson", 10000), ("poisson", 1000),
         ("background", 2.0), ("background", 10.0), ("zero_shift", 0.01), ("zero_shift", 0.02), ("zero_shift", 0.05),
         ("broaden", 0.05), ("broaden", 0.1), ("impurity", 2.0), ("impurity", 10.0)]
AXES = ["strain_a", "strain_b", "strain_c"]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory of an indexed-reflection model predicting strain_a/b/c")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-every", type=int, default=6, help="full refinement on sample_in_structure %% K == 0")
    ap.add_argument("--full-cases", default="clean,noise 2.0,poisson 1000,background 10.0,zero_shift 0.02,"
                    "zero_shift 0.05,broaden 0.1,impurity 10.0", help="comma list of 'kind level'; 'none' disables")
    ap.add_argument("--cases", default=None, help="comma list of 'kind level' (default: the whole suite)")
    ap.add_argument("--init-half", type=float, default=DEFAULTS.init_half)
    ap.add_argument("--band-deg", type=float, default=5.0)
    ap.add_argument("--kernel-half-deg", type=float, default=1.2)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = read_json(Path(args.run) / "config.json")["config"]
    data, targets, splits = build_data(cfg)
    if [t.name for t in targets] != AXES:
        raise ValueError(f"expected targets {AXES}, got {[t.name for t in targets]}")
    ds = splits["val"]
    model = build_model(cfg["model"], targets, data.grid).to(device).eval()
    ck = torch.load(Path(args.run) / "checkpoint_best.pt", map_location=device, weights_only=False)
    _load_trainable(model, ck["model_trainable"])
    scales = torch.tensor([t.scale for t in targets])

    root = Path(cfg["data"]["root"])
    structures = cfg["data"]["reflections"]["structures"]
    L0 = np.load(root / "lattice_before.npy", mmap_mode="r")
    first = ds.frame.groupby("structure_index")["xrd_row"].min()
    crystals = load_reference_crystals(structures, {int(k): np.asarray(L0[int(v)]) for k, v in first.items()})
    kernels, _, _ = calibrate_profile(root, structures, args.band_deg, args.kernel_half_deg, device)
    band_bins = int(round(args.band_deg / STEP))
    opt = SimpleNamespace(**{**vars(DEFAULTS), "init_half": args.init_half})

    frame = ds.frame.reset_index(drop=True)
    labels = frame[AXES].to_numpy(np.float64)
    in_full = (frame["sample_in_structure"].to_numpy() % args.full_every) == 0
    full_cases = set() if args.full_cases == "none" else {c.strip() for c in args.full_cases.split(",")}
    suite = SUITE if not args.cases else [(c.split()[0], float(c.split()[1])) for c in args.cases.split(",")]
    orbits = {}  # symmetry-equivalent axial-only descriptions of every label

    def errors(i, e):
        if i not in orbits:
            c = crystals[int(frame.at[i, "structure_index"])]
            e_img, d_img = orbit_cells(c, labels[i][None])
            orbits[i] = e_img[0][np.abs(d_img[0]).max(-1) < 1e-6]
        t = labels[i]
        rms = lambda v: float(np.sqrt((v**2).mean()))  # noqa: E731
        return dict(axis_ae_sym=float(np.abs(orbits[i] - e).mean(1).min()),
                    sorted_ae=float(np.abs(np.sort(e) - np.sort(t)).mean()), rms_ae=abs(rms(e) - rms(t)),
                    mean_ae=float(abs(e.mean() - t.mean())), dev_ae=float(abs(e.std() - t.std())))

    rows, timing = [], []
    for kind, level in suite:
        case = f"{kind} {level}"
        gen = torch.Generator(device=device).manual_seed(args.seed)
        t_nn = t_seed = t_full = 0.0
        n_full = 0
        mem = {}
        for b in make_loader(ds, args.batch_size, shuffle=False):
            idx = b["index"].numpy()
            b = to_device(b, device)
            if kind != "clean":
                b = apply_corruption(b, {"kind": kind, "level": level}, data.grid.start, data.grid.step, gen)
            torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
            sync(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                pred = (model(b)["pred"].float().cpu() / scales).numpy().astype(np.float64)
            sync(device)
            t_nn += time.perf_counter() - t0
            if device.type == "cuda":
                mem["proposal"] = max(mem.get("proposal", 0), torch.cuda.max_memory_allocated())
            Y = b["perturbed"].float()
            for j, i in enumerate(idx):
                i = int(i)
                c = crystals[int(frame.at[i, "structure_index"])]
                meta = dict(case=case, kind=kind, level=level, xrd_row=int(frame.at[i, "xrd_row"]),
                            structure_index=int(frame.at[i, "structure_index"]),
                            crystal_system=frame.at[i, "crystal_system"], rms_group=frame.at[i, "rms_group"])
                rows.append({**meta, "method": "proposal", **dict(zip(["pa", "pb", "pc"], pred[j], strict=True)),
                             **errors(i, pred[j])})
                todo = [("proposal+local", pred[j])]
                if in_full[i] and case in full_cases:
                    todo.append(("full", None))
                for name, init in todo:
                    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
                    sync(device)
                    t0 = time.perf_counter()
                    e, sc = refine(Y[j], c, kernels, band_bins, device, opt, init)
                    sync(device)
                    dt = time.perf_counter() - t0
                    if name == "full":
                        t_full, n_full = t_full + dt, n_full + 1
                    else:
                        t_seed += dt
                    if device.type == "cuda":
                        mem[name] = max(mem.get(name, 0), torch.cuda.max_memory_allocated())
                    rows.append({**meta, "method": name, **dict(zip(["pa", "pb", "pc"], e, strict=True)),
                                 "score": float(sc), **errors(i, e)})
        n = len(ds)
        timing.append(dict(case=case, proposal_s=t_nn / n, local_s=t_seed / n, full_s=t_full / max(n_full, 1),
                           n=n, n_full=n_full, **{f"mem_mb_{k}": v / 2**20 for k, v in mem.items()}))
        print(f"[done] {case}: proposal {t_nn / n * 1e3:.2f} ms, local {t_seed / n * 1e3:.1f} ms, "
              f"full {t_full / max(n_full, 1):.2f} s (n={n_full})", flush=True)
        pd.DataFrame(rows).to_csv(out / "samples.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "samples.csv", index=False)
    sub = set(frame.loc[in_full, "xrd_row"])
    df["subset"] = df["xrd_row"].isin(sub)
    cols = ["axis_ae_sym", "sorted_ae", "rms_ae", "mean_ae", "dev_ae"]

    def agg(g):
        return pd.Series({**{c: g[c].mean() * 1e6 for c in cols}, "axis_median": g["axis_ae_sym"].median() * 1e6,
                          "pct_over_1e-3": 100 * (g["axis_ae_sym"] > 1e-3).mean(), "n": len(g)})

    order = list(dict.fromkeys(df["case"]))
    allv = df[df["method"] != "full"].groupby(["case", "method"]).apply(agg, include_groups=False).reset_index()
    allv["samples"] = "all"
    subv = df[df["subset"]].groupby(["case", "method"]).apply(agg, include_groups=False).reset_index()
    subv["samples"] = "subset"
    summ = pd.concat([allv, subv])
    summ["case"] = pd.Categorical(summ["case"], order)
    summ = summ.sort_values(["samples", "case", "method"])
    summ.to_csv(out / "summary.csv", index=False)
    tm = pd.DataFrame(timing)
    tm.to_csv(out / "timing.csv", index=False)
    piv = summ.pivot_table(index="case", columns=["samples", "method"], values="axis_ae_sym", observed=True).round(0)
    (out / "summary.md").write_text(
        "Symmetry-aware per-axis val MAE x 1e6 (real Production DB v1, validation split).\n\n" + piv.to_markdown()
        + "\n\nSeconds per pattern and peak GPU memory (MB):\n\n" + tm.round(4).to_markdown(index=False) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(
        provenance="production_v1", split="val", test_evaluated=False, run=str(args.run), args=vars(args),
        structures=int(frame["structure_index"].nunique()), samples=len(ds), subset_samples=int(in_full.sum()),
        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        note="timings measured while other jobs may share the GPU"), indent=1))
    print(piv.to_string())
    print(tm.round(4).to_string())


if __name__ == "__main__":
    main()

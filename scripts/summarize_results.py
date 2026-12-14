#!/usr/bin/env python
"""Aggregate run / baseline results into tables, paired comparisons and figures.

  python scripts/summarize_results.py --root outputs/smoke
  python scripts/summarize_results.py --root outputs/prod_v1 --reference baselines/ridge_physics --split val

Writes <root>/summary/{results.csv, results.md, paired_vs_<ref>.csv, mae_ci.png, mae_by_band.png, parity.png}.
Paired comparisons resample structures (cluster bootstrap) on the identical validation samples.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simxrd_ml.data.synthetic import RMS_BANDS  # noqa: E402
from simxrd_ml.evaluation.metrics import paired_difference_bootstrap  # noqa: E402
from simxrd_ml.utils.io import read_json  # noqa: E402

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4 (fixed order)
BASELINE_GRAY = "#9c9c9c"
BANDS = [b[2] for b in RMS_BANDS]


def collect(root: Path, split: str, target: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows, preds = [], {}
    for res in sorted(root.glob("*/results.json")):
        run = res.parent
        r = read_json(res)
        if split not in r:
            continue
        cfg = read_json(run / "config.json")
        mcfg = cfg["config"]["model"]
        bb = mcfg.get("backbone", {}) if mcfg.get("name") not in ("G", "raw_window", "paired_cnn", "collab_cnn") else {}
        m = r[split][target]
        boot = m.get("bootstrap", {}).get("mae", {})
        bands = m.get("by_rms_band_eval", {})
        rows.append({
            "run": run.name, "kind": "model", "model": mcfg.get("name"),
            "grid_method": (bb.get("grid_adapter") or {}).get("method"), "init": bb.get("init"),
            "trainability": (bb.get("trainability") or {}).get("preset"),
            "trainable_params": r["parameters"]["trainable"], "best_epoch": r.get("best_epoch"),
            "mae": m["overall"]["mae"], "mae_ci_low": boot.get("ci_low"), "mae_ci_high": boot.get("ci_high"),
            "rmse": m["overall"]["rmse"], "r2": m["overall"]["r2"], "structure_macro_mae": m.get("structure_macro_mae"),
            "zero_strain_mean_pred": m.get("exact_zero", {}).get("mean_pred"),
            **{f"mae_{b}": bands.get(b, {}).get("mae") for b in BANDS},
            "train_seconds": r.get("train_seconds"), "peak_memory_mb": r.get("peak_memory_mb"),
            "infer_samples_per_s": r[split].get("inference_samples_per_s"),
        })
        p = run / f"predictions_{split}.csv"
        if p.exists():
            preds[run.name] = pd.read_csv(p)
    for summ in sorted(root.glob("*/summary.json")):
        s = read_json(summ)
        for name, by in s.get("baselines", {}).items():
            if split not in by or target not in by[split]:
                continue
            m = by[split][target]
            boot = m.get("bootstrap", {}).get("mae", {})
            bands = m.get("by_rms_band_eval", {})
            key = f"{summ.parent.name}/{name}"
            rows.append({"run": key, "kind": "baseline", "model": name, "trainable_params": 0,
                         "mae": m["overall"]["mae"], "mae_ci_low": boot.get("ci_low"), "mae_ci_high": boot.get("ci_high"),
                         "rmse": m["overall"]["rmse"], "r2": m["overall"]["r2"],
                         "structure_macro_mae": m.get("structure_macro_mae"),
                         "zero_strain_mean_pred": m.get("exact_zero", {}).get("mean_pred"),
                         **{f"mae_{b}": bands.get(b, {}).get("mae") for b in BANDS}})
            p = summ.parent / name / f"predictions_{split}.csv"
            if p.exists():
                preds[key] = pd.read_csv(p)
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True), preds


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_mae(df: pd.DataFrame, out: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(d) + 1.2), dpi=150)
    y = np.arange(len(d))
    colors = [BASELINE_GRAY if k == "baseline" else SERIES[0] for k in d["kind"]]
    ax.barh(y, d["mae"], height=0.55, color=colors, edgecolor="white", linewidth=1)
    lo = (d["mae"] - d["mae_ci_low"]).clip(lower=0).fillna(0)
    hi = (d["mae_ci_high"] - d["mae"]).clip(lower=0).fillna(0)
    ax.errorbar(d["mae"], y, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ax.set_yticks(y, d["run"], fontsize=7, color=INK)
    ax.set_xlabel("validation MAE (strain_rms) with 95% structure-bootstrap CI", color=INK2, fontsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    _style(ax)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=SERIES[0], label="neural model"), Patch(color=BASELINE_GRAY, label="physical baseline")],
              frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_bands(df: pd.DataFrame, out: Path, k: int = 4) -> None:
    import matplotlib.pyplot as plt

    top = pd.concat([df[df.kind == "model"].head(k - 1), df[df.kind == "baseline"].head(1)]).head(k)
    bands = [b for b in BANDS if f"mae_{b}" in df.columns and df[f"mae_{b}"].notna().any()]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    for i, (_, r) in enumerate(top.iterrows()):
        ax.plot(range(len(bands)), [r[f"mae_{b}"] for b in bands], marker="o", markersize=4, linewidth=2,
                color=SERIES[i % len(SERIES)], label=r["run"])
    ax.set_xticks(range(len(bands)), bands, fontsize=7, rotation=20)
    ax.set_ylabel("validation MAE", color=INK2, fontsize=8)
    ax.set_title("Error by true strain_rms band", color=INK, fontsize=10, loc="left")
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_parity(preds: dict, names: list[str], target: str, out: Path) -> None:
    import matplotlib.pyplot as plt

    names = [n for n in names if n in preds][:4]
    if not names:
        return
    fig, axes = plt.subplots(1, len(names), figsize=(3.1 * len(names), 3.1), dpi=150, squeeze=False)
    for ax, n in zip(axes[0], names):
        d = preds[n]
        y, p = d[f"{target}_true"], d[f"{target}_pred"]
        lim = float(np.nanmax([y.max(), p.max()])) * 1.05
        ax.plot([0, lim], [0, lim], color=INK2, linewidth=1)
        ax.scatter(y, p, s=8, color=SERIES[0], alpha=0.5, linewidths=0)
        ax.set_xlim(0, lim)
        ax.set_ylim(min(0, float(p.min())), lim)
        ax.set_title(n, fontsize=7, color=INK, loc="left")
        ax.set_xlabel("true", fontsize=7, color=INK2)
        ax.set_ylabel("predicted", fontsize=7, color=INK2)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--target", default="strain_rms")
    ap.add_argument("--reference", nargs="*", default=None, help="runs to compare every other run against")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    df, preds = collect(root, args.split, args.target)
    if df.empty:
        sys.exit(f"No results under {root}")
    df.to_csv(out / "results.csv", index=False)
    cols = ["run", "kind", "grid_method", "init", "trainable_params", "mae", "mae_ci_low", "mae_ci_high", "rmse", "r2",
            "zero_strain_mean_pred"]
    md = df[[c for c in cols if c in df.columns]].copy()
    for c in ("mae", "mae_ci_low", "mae_ci_high", "rmse", "zero_strain_mean_pred"):
        md[c] = md[c].map(lambda v: f"{v:.6f}" if pd.notna(v) else "")
    md["r2"] = md["r2"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "")
    (out / "results.md").write_text(md.to_markdown(index=False) if hasattr(md, "to_markdown") else md.to_string())
    print(md.to_string(index=False))

    refs = args.reference or [n for n in df["run"] if n.endswith("ridge_physics")][:1]
    for ref in refs:
        if ref not in preds:
            print(f"reference {ref} has no predictions; skipped")
            continue
        recs = []
        for n, p in preds.items():
            if n == ref:
                continue
            b = paired_difference_bootstrap(p, preds[ref], args.target, n_boot=args.n_boot)
            recs.append({"run": n, "reference": ref, "mae_diff": b["estimate"], "ci_low": b["ci_low"],
                         "ci_high": b["ci_high"], "n_structures": b["n_groups"],
                         "verdict": "better" if b["ci_high"] < 0 else ("worse" if b["ci_low"] > 0 else "inconclusive")})
        pr = pd.DataFrame(recs).sort_values("mae_diff")
        pr.to_csv(out / f"paired_vs_{ref.replace('/', '__')}.csv", index=False)
        print(f"\nPaired MAE difference vs {ref} (negative = better than reference; structure bootstrap):")
        print(pr.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    if not args.no_plots:
        plot_mae(df, out / "mae_ci.png", f"{root.name}: {args.split} MAE ({args.target})")
        plot_bands(df, out / "mae_by_band.png")
        plot_parity(preds, list(df["run"]), args.target, out / "parity.png")
        print(f"figures in {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Run an experiment matrix: a YAML list of training runs (and baseline runs) sharing a base config.

  python scripts/run_experiments.py --matrix configs/experiments/matrix_cpu_smoke.yaml
  python scripts/run_experiments.py --matrix configs/experiments/matrix_production_v1.yaml --group grid --dry-run
  python scripts/run_experiments.py --matrix <m> --only 'gB_*' --force

Matrix format::

    base: configs/experiments/smoke_cpu.yaml     # base training config (train.py --config)
    output_dir: outputs/smoke                    # run.output_dir for every run
    common: [run.n_boot=200]                     # overrides applied to every run
    seeds: [0]                                   # default seeds (run name gets _s<seed> when >1 seed)
    runs:
      - {name: gB_A_frozen, group: grid, overrides: [model.backbone.grid_adapter.method=G-B]}
      - {name: baselines, kind: baselines, data: data/grid_study/r10-80_s0.02}

Each run is executed in its own subprocess (isolates memory / CUDA state; one failure does not stop the
matrix). A run whose results.json exists is skipped unless --force. Status is appended to
<output_dir>/matrix_status.jsonl. The test split is never touched unless a run sets run.evaluate_test=true.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def expand(matrix: dict) -> list[dict]:
    seeds = matrix.get("seeds", [0])
    out = []
    for r in matrix["runs"]:
        rs = r.get("seeds", seeds)
        for s in rs if r.get("kind", "train") == "train" else [None]:
            e = dict(r)
            if s is not None:
                e["seed"] = s
                if len(rs) > 1:
                    e["name"] = f"{r['name']}_s{s}"
            out.append(e)
    return out


def command(run: dict, matrix: dict, out_dir: Path) -> list[str]:
    py = sys.executable
    if run.get("kind", "train") == "baselines":
        data = os.path.expandvars(str(run["data"]))
        if "${" in data or data.startswith("$"):
            raise SystemExit(f"run {run['name']}: unresolved environment variable in data path {run['data']}")
        cmd = [py, str(ROOT / "scripts" / "run_baselines.py"), "--data", data, "--out",
               str(out_dir / run["name"])] + [str(a) for a in run.get("args", [])]
        return cmd
    base = run.get("base", matrix["base"])
    ov = list(matrix.get("common", [])) + list(run.get("overrides", []))
    ov += [f"run.name={run['name']}", f"run.output_dir={out_dir}", f"run.seed={run['seed']}",
           f"model.backbone.seed={run['seed']}"]
    return [py, str(ROOT / "scripts" / "train.py"), "--config", str(base), *ov]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="glob patterns on run names")
    ap.add_argument("--group", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run runs that already have results")
    ap.add_argument("--resume", action="store_true", help="pass --resume to interrupted training runs")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    matrix = yaml.safe_load(open(args.matrix))
    out_dir = Path(os.path.expandvars(args.output_dir or matrix.get("output_dir", "outputs/matrix")))
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    runs = expand(matrix)
    if args.only:
        runs = [r for r in runs if any(fnmatch.fnmatch(r["name"], p) for p in args.only)]
    if args.group:
        runs = [r for r in runs if r.get("group") in args.group]
    print(f"{len(runs)} runs -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    status_f = out_dir / "matrix_status.jsonl"
    n_fail = 0
    for r in runs:
        rdir = out_dir / r["name"]
        done = (rdir / ("summary.json" if r.get("kind") == "baselines" else "results.json")).exists()
        cmd = command(r, matrix, out_dir)
        if done and not args.force:
            print(f"[skip] {r['name']} (results exist)")
            continue
        if args.force and r.get("kind", "train") == "train":
            cmd.append("run.overwrite=true")
        elif args.resume and r.get("kind", "train") == "train" and (rdir / "checkpoint_last.pt").exists():
            cmd.insert(cmd.index("--config"), "--resume")
        elif r.get("kind", "train") == "train" and (rdir / "config.json").exists():
            cmd.append("run.overwrite=true")  # incomplete previous attempt without results
        print(f"[run ] {r['name']} ({r.get('group', '-')}): {' '.join(cmd[1:])}", flush=True)
        if args.dry_run:
            continue
        rdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(rdir / "stdout.log", "w") as log:
            p = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        rec = {"name": r["name"], "group": r.get("group"), "returncode": p.returncode,
               "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "cmd": cmd[1:]}
        with open(status_f, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if p.returncode != 0:
            n_fail += 1
            tail = (rdir / "stdout.log").read_text().splitlines()[-8:]
            print(f"[FAIL] {r['name']} rc={p.returncode}\n  " + "\n  ".join(tail), flush=True)
        else:
            print(f"[ ok ] {r['name']} {rec['seconds']}s", flush=True)
    if n_fail:
        sys.exit(f"{n_fail} run(s) failed; see {status_f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Environment diagnostics (read-only). Run first on any new machine, e.g. the DGX Spark.

  python scripts/doctor.py                    # report; exit code 1 if a required check fails
  python scripts/doctor.py --require-cuda     # additionally fail if CUDA is not usable (production runs)
  python scripts/doctor.py --gpu-smoke        # tiny bf16/fp32 matmul + encoder forward on the GPU
  python scripts/doctor.py --json outputs/doctor.json

Never modifies drivers, services or other processes. ``nvidia-smi`` is only queried.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Replace the scripts/ directory on sys.path with src/: scripts/profile.py would otherwise shadow the stdlib
# ``profile`` module (imported lazily by torch via cProfile).
sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "", required: bool = True) -> bool:
    RESULTS.append({"check": name, "ok": bool(ok), "required": required, "detail": detail})
    tag = "ok " if ok else ("FAIL" if required else "warn")
    print(f"[{tag}] {name}: {detail}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--gpu-smoke", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    import platform

    check("python>=3.10", sys.version_info >= (3, 10), platform.python_version())
    check("platform", True, f"{platform.system()} {platform.machine()} ({platform.platform()})", required=False)
    for mod, req in (("numpy", True), ("scipy", True), ("pandas", True), ("yaml", True), ("matplotlib", False),
                     ("pymatgen", False)):
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", None)
            if ver is None:
                from importlib.metadata import version

                ver = version({"yaml": "PyYAML"}.get(mod, mod))
            check(f"import {mod}", True, ver, required=req)
        except Exception as e:  # noqa: BLE001
            check(f"import {mod}", False, str(e), required=req)

    import torch

    from simxrd_ml.utils.device import device_report

    rep = device_report()
    check("torch", True, f"{torch.__version__} (CUDA build {torch.version.cuda})")
    cuda_ok = check("cuda available", rep.cuda_available,
                    json.dumps(rep.cuda_devices) if rep.cuda_available else
                    "torch.cuda.is_available() is False" + (" — CPU-only torch build" if torch.version.cuda is None else ""),
                    required=args.require_cuda)
    if cuda_ok:
        check("bf16 supported", rep.bf16_supported, "", required=False)
        cap = torch.cuda.get_device_capability(0)
        arches = torch.cuda.get_arch_list()
        sm = f"sm_{cap[0]}{cap[1]}"
        check("torch compiled for device arch", any(a.endswith(f"{cap[0]}{cap[1]}") for a in arches) or
              any(a.startswith("compute_") for a in arches), f"device {sm}; torch arch list {arches}", required=False)
    if shutil.which("nvidia-smi"):
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
            check("nvidia-smi", q.returncode == 0, q.stdout.strip() or q.stderr.strip(), required=False)
            q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20)
            check("other GPU processes (informational, never touched)", True, q.stdout.strip() or "none", required=False)
        except Exception as e:  # noqa: BLE001
            check("nvidia-smi", False, str(e), required=False)
    else:
        check("nvidia-smi", False, "not on PATH", required=False)

    # Project assets
    from simxrd_ml.backbones import checkpoints as ck
    from simxrd_ml.backbones import upstream as up

    try:
        check("upstream source (pinned)", True, f"{up.upstream_dir()} {up.verify_upstream()}")
    except Exception as e:  # noqa: BLE001
        check("upstream source (pinned)", False, f"{e} — run scripts/fetch_pretrained.py --upstream-only")
    avail = ck.available_variants()
    check("checkpoints extracted", ck.DEFAULT_VARIANT in avail, f"{avail} in {ck.checkpoint_root()}")
    for var, env in (("SIMXRD_PRODUCTION_V1_ROOT", "Production DB v1"), ("SIMXRD_PRODUCTION_V2_ROOT", "Production DB v2")):
        v = os.environ.get(var)
        if v:
            from simxrd_ml.data.paired import resolve_dataset_root

            try:
                root = resolve_dataset_root(v)
                check(f"{env} ({var})", True, str(root), required=False)
            except Exception as e:  # noqa: BLE001
                check(f"{env} ({var})", False, str(e), required=False)
        else:
            check(f"{env} ({var})", False, "not set", required=False)
    from simxrd_ml.utils.io import project_root

    for d in ("cache", "outputs", "checkpoints"):
        p = project_root() / d
        p.mkdir(exist_ok=True)
        free = shutil.disk_usage(p).free / 1e9
        check(f"disk free at {d}/", free > 20, f"{free:.1f} GB", required=False)

    if args.gpu_smoke and cuda_ok:
        dev = torch.device("cuda")
        a = torch.randn(4096, 4096, device=dev)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(10):
            a @ a
        torch.cuda.synchronize()
        check("fp32 matmul", True, f"{10 * 2 * 4096**3 / (time.time() - t) / 1e12:.1f} TFLOP/s", required=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = time.time()
            for _ in range(10):
                a @ a
            torch.cuda.synchronize()
        check("bf16 autocast matmul", True, f"{10 * 2 * 4096**3 / (time.time() - t) / 1e12:.1f} TFLOP/s", required=False)
        if ck.DEFAULT_VARIANT in avail:
            from simxrd_ml.models.backbone_factory import build_backbone
            from simxrd_ml.preprocessing.grid import PRODUCTION_V1_GRID

            bb = build_backbone({"grid_adapter": {"method": "G-B"}}, PRODUCTION_V1_GRID).to(dev)
            y = torch.rand(64, PRODUCTION_V1_GRID.n, device=dev) * 100
            with torch.no_grad():
                f32 = bb.encode(y, ("pooled",))["pooled"]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f16 = bb.encode(y, ("pooled",))["pooled"].float()
            rel = float((f16 - f32).norm() / f32.norm())
            check("encoder forward on GPU (bf16 vs fp32 rel. diff)", rel < 0.05, f"{rel:.4f}", required=False)
        del a
        torch.cuda.empty_cache()

    failed = [r for r in RESULTS if r["required"] and not r["ok"]]
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"device": rep.to_dict(), "results": RESULTS}, indent=2))
    print(f"\n{len(failed)} required check(s) failed" if failed else "\nall required checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

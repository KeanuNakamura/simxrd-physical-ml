#!/usr/bin/env python
"""Robustness of trained models to an imperfect reference and to instrument effects (validation split only).

Each model is evaluated on the *same* validation samples with one corruption at a time applied to the inputs
(``simxrd_ml.data.corruptions``); labels are unchanged. Models: run directories written by ``scripts/train.py``
(``name=path``), and collaborator-format checkpoints (``name=collab:path/to/best_model.pt``, their exact Model C).

  python scripts/robustness_eval.py --out outputs/prod_v1n/robustness \
      H=outputs/prod_v1n/n1_H_base G=outputs/prod_v1n/n1_G_base C_ext=collab:outputs/prod_v1/collab/C_ext40_s2/best_model.pt

Writes ``robustness.csv`` (model, target, kind, level, mae, rmse, bias, n) and ``robustness.md``. The test split is never read.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from simxrd_ml.data.corruptions import apply_corruption  # noqa: E402
from simxrd_ml.data.paired import make_loader  # noqa: E402
from simxrd_ml.models.registry import build_model  # noqa: E402
from simxrd_ml.training.trainer import _load_trainable, build_data, to_device  # noqa: E402
from simxrd_ml.utils.io import read_json  # noqa: E402

# (kind, levels): severities chosen to bracket realistic laboratory conditions
SUITE = [
    ("clean", [0.0]),
    ("ref_drop", [0.1, 0.3, 0.5]),
    ("ref_intensity", [0.3, 1.0]),
    ("ref_jitter", [0.02, 0.05, 0.1]),
    ("ref_scale", [0.0005, 0.001, 0.002, 0.005, 0.01]),
    ("ref_extra", [2, 5]),
    ("ref_swap", [0.0]),
    ("noise", [0.2, 0.5, 1.0, 2.0]),
    ("poisson", [10000, 1000]),
    ("background", [2.0, 10.0]),
    ("zero_shift", [0.005, 0.01, 0.02, 0.05]),
    ("broaden", [0.05, 0.1]),
    ("impurity", [2.0, 10.0]),
]


def load_model(spec: str, device):
    name, path = spec.split("=", 1)
    if path.startswith("collab:"):
        ref_run = None
        cfg_model = {"name": "collab_cnn", "kind": "C", "checkpoint": path[len("collab:"):]}
    else:
        ref_run = Path(path)
        cfg_model = None
    return name, ref_run, cfg_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="name=run_dir or name=collab:checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=None, help="needed when only collab checkpoints are given")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA requested but unavailable")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    base_cfg = None
    specs = [load_model(m, device) for m in args.models]
    for _, run, _ in specs:
        if run is not None:
            base_cfg = read_json(run / "config.json")["config"]
            break
    for name, run, cfg_model in specs:
        if run is not None:
            cfg = read_json(run / "config.json")["config"]
        else:
            if base_cfg is None and not args.data_root:
                sys.exit("--data-root is required when no run directory is given")
            root = args.data_root or base_cfg["data"]["root"]
            cfg = {"data": {"root": root, "targets": ["strain_rms"]}, "model": cfg_model}
        if cfg["data"].get("cv"):
            sys.exit(f"{name}: cross-validation runs have a different validation set; not comparable here")
        data, targets, splits = build_data(cfg)
        ds = splits["val"]
        model = build_model(cfg["model"], targets, data.grid).to(device).eval()
        if run is not None:
            ck = torch.load(run / "checkpoint_best.pt", map_location=device, weights_only=False)
            _load_trainable(model, ck["model_trainable"])
        scales = torch.tensor([t.scale for t in targets])
        for kind, levels in SUITE:
            for level in levels:
                gen = torch.Generator(device=device).manual_seed(args.seed)
                preds, trues = [], []
                with torch.no_grad():
                    for b in make_loader(ds, args.batch_size, shuffle=False):
                        b = to_device(b, device)
                        if kind != "clean":
                            b = apply_corruption(b, {"kind": kind, "level": level}, data.grid.start, data.grid.step, gen)
                        preds.append(model(b)["pred"].float().cpu() / scales)
                        trues.append(b["target"].float().cpu() / scales)
                p, y = torch.cat(preds).numpy(), torch.cat(trues).numpy()
                for j, t in enumerate(targets):
                    err = p[:, j] - y[:, j]
                    rows.append({"model": name, "target": t.name, "reference": cfg["data"].get("reference", "ideal"),
                                 "kind": kind, "level": level, "mae": float(np.abs(err).mean()),
                                 "rmse": float(np.sqrt((err**2).mean())), "bias": float(err.mean()), "n": int(len(err))})
        print(f"[done] {name}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "robustness.csv", index=False)
    df["case"] = df["kind"] + " " + df["level"].astype(str)
    df["col"] = np.where(df["target"] == "strain_rms", df["model"], df["model"] + ":" + df["target"])
    piv = df.pivot(index="case", columns="col", values="mae").reindex(list(dict.fromkeys(df["case"])))
    (out / "robustness.md").write_text((piv * 1e6).round(0).to_markdown() + "\n\nval MAE x 1e6 (validation split).\n")
    print((piv * 1e6).round(0).to_string())


if __name__ == "__main__":
    main()

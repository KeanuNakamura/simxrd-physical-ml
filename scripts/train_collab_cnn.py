#!/usr/bin/env python
"""Train / evaluate the collaborator's Model A or Model C with *their* code.

Their classes (``StrainCNN``, ``StrainCNNModelC``) and dataset (``PairedStrainDataset``) are imported unmodified
from ``references/model_c/model_baseline``; only the dataset root is redirected (module attribute ``DATA_ROOT``).
The loop reproduces ``train_model_c_production_v1.py``: Adam(lr 1e-4), MSE on target×100, batch 32, shuffled,
early stopping on validation MSE with patience 4, best epoch = minimum validation MSE. Differences, all explicit
flags: ``--epochs`` (theirs: 10), ``--seed`` (theirs: 20261102), ``--device`` (theirs: CPU) and
``--patience``. Model A uses the perturbed channel only (their ``StrainCNN``, 1 input channel).

  python scripts/train_collab_cnn.py --root data/surrogate_v1_wpem --kind C --out outputs/collab/c_s0 --device cuda
  python scripts/train_collab_cnn.py --root data/surrogate_v1_wpem --kind C --eval-only \
      --checkpoint checkpoints/collab_model_c/best_model.pt --out outputs/collab/ckpt_zero_shot

Writes ``history.csv``, ``best_model.pt`` (their format), ``predictions_val.csv`` (physical units),
``results.json``. The test split is never touched.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1] / "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from simxrd_ml.utils.io import project_root, sha256_file  # noqa: E402

COLLAB_C_SHA256 = "fd189655f72db4657f8d9a90c59af9be08c4bf7e4c13ac9d007916e72fcdeea2"
TARGET_SCALE = 100.0


def import_collab(root: Path):
    ref = project_root() / "references" / "model_c"
    sys.path.insert(0, str(ref))
    import model_baseline.paired_dataset_v1 as pdv
    from model_baseline.strain_cnn_model_c import StrainCNNModelC
    from model_baseline.strain_cnn_v1 import StrainCNN

    pdv.DATA_ROOT = Path(root)  # the only redirection: their dataset reads Path(DATA_ROOT) in __init__
    return pdv.PairedStrainDataset, StrainCNN, StrainCNNModelC


class PerturbedOnly(torch.utils.data.Dataset):
    """Model A input: channel 1 (perturbed) of their paired sample, shape (1, 3500)."""

    def __init__(self, ds):
        self.ds, self.rows = ds, ds.rows

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x[1:2], y


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        p, _ = model(x.to(device))
        preds.append(p.float().cpu())
        ys.append(y)
    p, y = torch.cat(preds).numpy()[:, 0], torch.cat(ys).numpy()[:, 0]
    mse_scaled = float(np.mean((p - y) ** 2))
    err = (p - y) / TARGET_SCALE
    return mse_scaled, float(np.mean(np.abs(err))), float(math.sqrt(np.mean(err**2))), p / TARGET_SCALE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset dir with ideal_xrd.npy, perturbed_xrd.npy, CSVs")
    ap.add_argument("--kind", choices=["A", "C"], default="C")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--train-structure-fraction", type=float, default=1.0,
                    help="train on a deterministic structure-level subset (same subset as data.train_structure_fraction)")
    ap.add_argument("--fraction-seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    Paired, StrainCNN, StrainCNNModelC = import_collab(Path(args.root))
    tr_ds, va_ds = Paired("train"), Paired("val")
    if args.train_structure_fraction < 1.0:  # data-efficiency curve: identical structure subset to scripts/train.py
        from simxrd_ml.data.paired import PairedXRDData, structure_fraction

        keep = set(structure_fraction(PairedXRDData(args.root), "train", args.train_structure_fraction, args.fraction_seed))
        tr_ds.rows = [r for r in tr_ds.rows if r["structure_index"] in keep]
    if args.kind == "A":
        tr_ds, va_ds = PerturbedOnly(tr_ds), PerturbedOnly(va_ds)
    model = (StrainCNNModelC() if args.kind == "C" else StrainCNN()).to(dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    meta = {"kind": args.kind, "root": str(Path(args.root).resolve()), "args": vars(args),
            "params": sum(p.numel() for p in model.parameters()), "torch": torch.__version__}
    manifest = Path(args.root) / "dataset_manifest.json"
    if manifest.exists():
        meta["dataset_provenance"] = json.loads(manifest.read_text()).get("provenance")
        meta["dataset_name"] = json.loads(manifest.read_text()).get("name")

    history, best = [], {"val_mse": math.inf}
    if args.eval_only:
        if not args.checkpoint:
            raise SystemExit("--eval-only needs --checkpoint")
        digest = sha256_file(args.checkpoint)
        if args.kind == "C" and digest != COLLAB_C_SHA256:
            raise ValueError(f"checkpoint SHA256 {digest} != pinned collaborator Model C {COLLAB_C_SHA256}")
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"], strict=True)
        meta["checkpoint"] = {"path": args.checkpoint, "sha256": digest, "epoch": state.get("epoch")}
    else:
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        crit = nn.MSELoss()
        bad = 0
        t_start = time.time()
        for ep in range(1, args.epochs + 1):
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            for x, y in tr_loader:
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad()
                pred, _ = model(x)
                loss = crit(pred, y)
                loss.backward()
                opt.step()
                tot += loss.item() * y.numel()
                n += y.numel()
            vmse, vmae, vrmse, _ = evaluate(model, va_loader, dev)
            history.append({"epoch": ep, "train_mse_scaled": tot / n, "val_mse_scaled": vmse, "val_mae": vmae,
                            "val_rmse": vrmse, "seconds": time.time() - t0})
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            improved = vmse < best["val_mse"]
            print(f"epoch {ep:3d} train {tot / n:.6f} val_mse {vmse:.6f} val_mae {vmae:.8f} "
                  f"val_rmse {vrmse:.8f}{' *' if improved else ''} ({time.time() - t0:.1f}s)", flush=True)
            if improved:
                best = {"val_mse": vmse, "epoch": ep}
                bad = 0
                torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "val_mse_scaled": vmse,
                            "val_mae": vmae, "val_rmse": vrmse, "target_scale": TARGET_SCALE}, out / "best_model.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    print("early stopping", flush=True)
                    break
        meta["train_seconds"] = time.time() - t_start
        state = torch.load(out / "best_model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"], strict=True)

    vmse, vmae, vrmse, pred = evaluate(model, va_loader, dev)
    vrows = pd.DataFrame(va_ds.rows)
    vrows["strain_rms_pred"] = pred
    vrows.rename(columns={"strain_rms": "strain_rms_true"}).to_csv(out / "predictions_val.csv", index=False)
    res = {**meta, "best_epoch": best.get("epoch", meta.get("checkpoint", {}).get("epoch")),
           "val": {"mse_scaled": vmse, "mae": vmae, "rmse": vrmse, "pred_std": float(np.std(pred)),
                   "n": len(pred), "n_negative": int((pred < 0).sum())},
           "test_evaluated": False}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["val"], indent=1))


if __name__ == "__main__":
    main()

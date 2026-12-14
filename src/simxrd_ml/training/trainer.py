"""Config-driven native-PyTorch training / evaluation loop.

Model selection and early stopping use the **validation split only**. The test split is evaluated only when
``run.evaluate_test: true`` is set explicitly, after training, on the best-validation checkpoint.
"""

from __future__ import annotations

import math
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from simxrd_ml.data.corruptions import apply_corruptions
from simxrd_ml.data.paired import (
    PairedSplit,
    PairedXRDData,
    cv_fold_structures,
    make_loader,
    structure_fraction,
)
from simxrd_ml.data.production_v2 import open_dataset
from simxrd_ml.data.schema import resolve_targets
from simxrd_ml.evaluation.metrics import evaluate_predictions, uncertainty_metrics
from simxrd_ml.models.backbone_factory import backbone_is_trainable
from simxrd_ml.models.registry import build_model, count_parameters
from simxrd_ml.training.feature_cache import CachedSplit, FeatureCache
from simxrd_ml.utils.device import device_report, resolve_device, resolve_precision
from simxrd_ml.utils.io import atomic_write_json, project_root, stable_hash
from simxrd_ml.utils.seed import seed_everything

DEFAULT_LR = {"new": 1e-3, "adapter": 1e-4, "tokenizer": 1e-5, "transformer": 1e-5, "pool": 1e-5, "head": 1e-5}


# --------------------------------------------------------------------------------------------- losses
def masked_loss(out: dict, target: torch.Tensor, mask: torch.Tensor, kind: str, weights: torch.Tensor,
                huber_delta: float = 0.1) -> torch.Tensor:
    pred = out["pred"].float()
    m = mask.float()
    if kind == "gaussian_nll":
        if "var" not in out:
            raise ValueError("gaussian_nll requires a probabilistic head")
        var = out["var"].float()
        per = 0.5 * (torch.log(var) + (pred - target) ** 2 / var)
    elif kind == "mse":
        per = (pred - target) ** 2
    elif kind == "l1":
        per = (pred - target).abs()
    elif kind == "huber":
        per = F.huber_loss(pred, target, reduction="none", delta=huber_delta)
    else:
        raise ValueError(kind)
    per_target = (per * m).sum(0) / m.sum(0).clamp(min=1)
    return (per_target * weights).sum() / weights.sum()


def orbit_min_loss(out: dict, orbit: torch.Tensor, mask: torch.Tensor, kind: str, weights: torch.Tensor) -> torch.Tensor:
    """Symmetry-aware loss: the error to the *nearest* symmetry-equivalent label vector.

    orbit (B, M, T) holds every equivalent description of the sample's deformation (padded with repeats). A plain
    per-component loss would pull the prediction towards the orbit mean, which is not a valid answer."""
    if kind not in ("mse", "l1"):
        raise ValueError("loss_symmetry=orbit_min supports mse and l1")
    diff = out["pred"].float().unsqueeze(1) - orbit
    per = diff**2 if kind == "mse" else diff.abs()
    w = (mask.float() * weights).unsqueeze(1)
    per_image = (per * w).sum(-1) / w.sum(-1).clamp(min=1e-12)  # (B, M)
    return per_image.min(1).values.mean()


# --------------------------------------------------------------------------------------------- optim
def build_optimizer(model, tcfg: dict) -> torch.optim.Optimizer:
    lrs = {**DEFAULT_LR, **(tcfg.get("lr") or {})}
    wd = float(tcfg.get("weight_decay", 0.01))
    if hasattr(model, "parameter_groups"):
        groups = model.parameter_groups()
    else:
        groups = {"new": [p for p in model.parameters() if p.requires_grad]}
    seen, pg = set(), []
    for name, params in groups.items():
        params = [p for p in params if p.requires_grad and id(p) not in seen]
        seen.update(id(p) for p in params)
        if params:
            pg.append({"params": params, "lr": float(lrs[name]), "weight_decay": wd, "name": name})
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in seen]
    if rest:
        pg.append({"params": rest, "lr": float(lrs["new"]), "weight_decay": wd, "name": "other"})
    return torch.optim.AdamW(pg, betas=(0.9, 0.999))


def build_scheduler(opt, tcfg: dict, total_steps: int):
    warm = int(tcfg.get("warmup_steps", 0) or round(float(tcfg.get("warmup_ratio", 0.05)) * total_steps))
    kind = tcfg.get("scheduler", "cosine")
    min_ratio = float(tcfg.get("min_lr_ratio", 0.05))

    def f(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        if kind == "constant":
            return 1.0
        prog = (step - warm) / max(1, total_steps - warm)
        return max(min_ratio, 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


# --------------------------------------------------------------------------------------------- data
def build_data(cfg: dict):
    dcfg = cfg["data"]
    data = open_dataset(dcfg)
    targets = resolve_targets(dcfg.get("targets"))
    subset = None
    frac = dcfg.get("train_structure_fraction")
    if frac is not None and float(frac) < 1.0:
        subset = structure_fraction(data, "train", float(frac), int(dcfg.get("fraction_seed", 0)))
    ms = dcfg.get("max_samples_per_split")
    ref = dcfg.get("reference", "ideal")
    kw = {"reference": ref}
    rc = dcfg.get("reflections")
    if rc:  # indexed reference reflections (hkl-derived token features) and symmetry-equivalent labels
        from simxrd_ml.physics.reflections import crystals_from_cells, load_reference_crystals

        first = data.samples.drop_duplicates("structure_index")
        L0, _ = data.lattices(first["xrd_row"].to_numpy())
        if hasattr(data, "conventional_cells"):  # v2 packages ship the reference cells in the label setting
            crystals = crystals_from_cells(data.conventional_cells())
        else:
            crystals = load_reference_crystals(rc["structures"],
                                               {int(s): L for s, L in zip(first["structure_index"], L0)})
        kw.update(reflections=crystals, max_reflections=int(rc.get("max_reflections", 192)),
                  symmetry_orbit=bool(rc.get("symmetry_orbit", False)))
    cv = dcfg.get("cv")
    if cv:  # structure-level K-fold inside train+val; the test split is untouched
        tr_ids, va_ids = cv_fold_structures(data, int(cv["folds"]), int(cv["fold"]), int(cv.get("seed", 0)))
        if frac is not None and float(frac) < 1.0:
            k = max(1, int(round(float(frac) * len(tr_ids))))
            pick = np.random.default_rng(int(dcfg.get("fraction_seed", 0))).choice(tr_ids, size=k, replace=False)
            tr_ids = sorted(int(i) for i in pick)
        src = ("train", "val")
        splits = {
            "train": PairedSplit(data, "train", targets, tr_ids, ms, source_splits=src, **kw),
            "val": PairedSplit(data, "val", targets, va_ids, ms, source_splits=src, **kw),
            "test": PairedSplit(data, "test", targets, None, ms, **kw),
        }
        return data, targets, splits
    splits = {
        "train": PairedSplit(data, "train", targets, subset, ms, **kw),
        "val": PairedSplit(data, "val", targets, None, ms, **kw),
        "test": PairedSplit(data, "test", targets, None, ms, **kw),
    }
    return data, targets, splits


# --------------------------------------------------------------------------------------------- helpers
def to_device(b: dict, device: torch.device) -> dict:
    out = {}
    for k, v in b.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = to_device(v, device)
        else:
            out[k] = v
    return out


def peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e6
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3  # Linux: KB → MB (process RSS high-water)


@torch.no_grad()
def predict(model, ds, device, batch_size: int, autocast_dtype=None, phys=None) -> pd.DataFrame:
    model.eval()
    targets = model.targets
    if len(ds) == 0:
        raise ValueError(f"Cannot predict on an empty split ({getattr(ds, 'split', '?')})")
    loader = make_loader(ds, batch_size, shuffle=False)
    preds, vars_, idxs = [], [], []
    for b in loader:
        if phys is not None:
            b["phys"] = torch.from_numpy(phys[b["index"].numpy()]).float()
        b = to_device(b, device)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            out = model(b)
        preds.append(out["pred"].float().cpu())
        if "var" in out:
            vars_.append(out["var"].float().cpu())
        idxs.append(b["index"].cpu())
    idx = torch.cat(idxs).numpy()
    P = torch.cat(preds).numpy().astype(np.float64)
    base = ds.frame.iloc[idx].reset_index(drop=True)
    keep = [c for c in ("xrd_row", "structure_index", "ideal_xrd_row", "split", "mp_id", "crystal_system",
                        "deformation_mode", "rms_group", "sample_in_structure") if c in base.columns]
    df = base[keep].copy()
    true = ds.target_values[idx]
    orbit = getattr(ds, "orbit_values", None)
    if orbit is not None:
        # symmetry-aware evaluation: compare with the nearest symmetry-equivalent label vector; the labelled one
        # is kept in <target>_label. Without this, the axis-label ambiguity is counted as model error.
        scale = np.array([t.scale for t in targets])
        d = (((P[:, None, :] - orbit[idx] * scale) ** 2) * ds.target_mask[idx][:, None, :]).sum(-1)
        true = orbit[idx][np.arange(len(idx)), d.argmin(1)]
    for j, t in enumerate(targets):
        if orbit is not None:
            df[f"{t.name}_label"] = np.where(ds.target_mask[idx, j], ds.target_values[idx, j], np.nan)
        df[f"{t.name}_true"] = np.where(ds.target_mask[idx, j], true[:, j], np.nan)
        df[f"{t.name}_pred"] = P[:, j] / t.scale
        if vars_:
            df[f"{t.name}_var"] = torch.cat(vars_).numpy()[:, j] / t.scale**2
    return df


def summarize(df: pd.DataFrame, targets, n_boot: int) -> dict:
    out = {}
    for t in targets:
        out[t.name] = evaluate_predictions(df, t.name, n_boot=n_boot)
        if f"{t.name}_var" in df.columns:
            ok = df[f"{t.name}_true"].notna()
            out[t.name]["uncertainty"] = uncertainty_metrics(df.loc[ok, f"{t.name}_true"], df.loc[ok, f"{t.name}_pred"],
                                                             df.loc[ok, f"{t.name}_var"])
    return out


# --------------------------------------------------------------------------------------------- main
def run_training(cfg: dict, resume: bool = False) -> Path:
    rcfg, tcfg, mcfg = cfg.get("run", {}), cfg.get("training", {}), cfg["model"]
    seed = int(rcfg.get("seed", 0))
    seed_everything(seed, bool(rcfg.get("deterministic", False)))
    device = resolve_device(rcfg.get("device", "auto"))
    amp = resolve_precision(rcfg.get("precision", "fp32"), device)
    if rcfg.get("threads"):
        torch.set_num_threads(int(rcfg["threads"]))
    out_root = Path(rcfg.get("output_dir") or project_root() / "outputs" / "runs")
    run_dir = out_root / rcfg.get("name", f"run_{stable_hash(cfg)[:10]}")
    ckpt_last, ckpt_best = run_dir / "checkpoint_last.pt", run_dir / "checkpoint_best.pt"
    if run_dir.exists() and (run_dir / "config.json").exists() and not resume and not rcfg.get("overwrite", False):
        raise FileExistsError(f"{run_dir} exists; use --resume or run.overwrite=true")
    run_dir.mkdir(parents=True, exist_ok=True)

    data, targets, splits = build_data(cfg)
    model = build_model(mcfg, targets, data.grid).to(device)
    phys = None
    if mcfg.get("name") in ("physics_hybrid", "F"):
        phys = physics_features_for_splits(data, splits, cfg)
        tr = torch.from_numpy(phys["train"]).float()
        model.set_feature_stats(tr.mean(0).to(device), tr.std(0).to(device))

    # Optional frozen-feature cache
    fc_cfg = tcfg.get("feature_cache") or {}
    use_cache = bool(fc_cfg.get("enabled", False)) and hasattr(model, "backbone") and hasattr(model, "feature_layers") \
        and not backbone_is_trainable(model.backbone) and mcfg.get("name") not in ("early_fusion", "B")
    if use_cache:
        cache = FeatureCache(fc_cfg.get("dir") or project_root() / "cache" / "features", model.backbone, data,
                             tuple(model.feature_layers), fc_cfg.get("dtype", "float32"))
        rows = {"ideal": np.concatenate([s.ideal_rows for s in splits.values()]),
                "perturbed": np.concatenate([s.rows for s in splits.values()])}
        cstats = cache.build(rows, device, int(fc_cfg.get("batch_size", 64)), amp)
        splits = {k: CachedSplit(v, cache, keep_raw=phys is not None) for k, v in splits.items()}
    else:
        cstats = None

    bs = int(tcfg.get("batch_size", 32))
    accum = int(tcfg.get("grad_accum", 1))
    epochs = int(tcfg.get("epochs", 10))
    nw = int(tcfg.get("num_workers", 0))
    train_loader = make_loader(splits["train"], bs, shuffle=True, seed=seed, num_workers=nw,
                               drop_last=len(splits["train"]) > bs, pin_memory=device.type == "cuda",
                               shuffle_block=int(tcfg.get("shuffle_block", 1)))
    steps_per_epoch = max(1, len(train_loader) // accum)
    max_steps = tcfg.get("max_steps")
    total_steps = steps_per_epoch * epochs if not max_steps else int(max_steps)
    opt = build_optimizer(model, tcfg)
    sched = build_scheduler(opt, tcfg, total_steps)
    loss_kind = tcfg.get("loss", "gaussian_nll" if mcfg.get("probabilistic") else "mse")
    loss_symmetry = tcfg.get("loss_symmetry", "none")
    if loss_symmetry not in ("none", "orbit_min"):
        raise ValueError("training.loss_symmetry must be none|orbit_min")
    augment = list(tcfg.get("augment") or [])  # training-time input corruptions (data/corruptions.py); never at eval
    if augment and use_cache:
        raise ValueError("training.augment needs raw inputs: disable training.feature_cache")
    weights = torch.tensor([t.weight for t in targets], device=device)
    clip = float(tcfg.get("clip_grad_norm", 1.0) or 0)
    es = tcfg.get("early_stopping") or {}
    patience, min_delta = int(es.get("patience", 5)), float(es.get("min_delta", 0.0))
    sel_metric = es.get("metric", "val_mae")

    state = {"epoch": 0, "step": 0, "best": math.inf, "best_epoch": None, "bad_epochs": 0, "history": [],
             "train_seconds": 0.0}
    if resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device, weights_only=False)
        _load_trainable(model, ck["model_trainable"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        state = ck["state"]
        # map_location moves the saved CPU generator state to the device; set_rng_state needs a CPU ByteTensor
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        if ck["rng"].get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in ck["rng"]["cuda"]])
        np.random.set_state(ck["rng"]["numpy"])
        print(f"Resumed from epoch {state['epoch']} step {state['step']}")

    params = count_parameters(model)
    meta = {
        "config": cfg, "targets": [t.to_dict() for t in targets], "dataset": data.info().to_dict(),
        "parameters": params, "device": device_report().to_dict(), "autocast": str(amp),
        "backbone": getattr(getattr(model, "backbone", None), "provenance", None),
        "feature_cache": None if cstats is None else {"dir": str(cache.dir), "bytes": cache.nbytes(), **cstats},
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_structures": {k: int(np.unique(getattr(v, "ds", v).structure_index).size) for k, v in splits.items()},
    }
    atomic_write_json(run_dir / "config.json", meta)
    print(f"[{run_dir.name}] model={mcfg['name']} params={params} device={device} amp={amp} "
          f"train={len(splits['train'])} val={len(splits['val'])} cache={'on' if use_cache else 'off'}", flush=True)

    stop_after = rcfg.get("stop_after_epochs")  # wall-time budgeting: stop this invocation, resume later
    epochs_this_call = 0
    while state["epoch"] < epochs and (not max_steps or state["step"] < total_steps):
        if stop_after is not None and epochs_this_call >= int(stop_after):
            print(f"  stopping after {epochs_this_call} epoch(s) this invocation (run.stop_after_epochs); "
                  "continue with --resume")
            return run_dir
        model.train()
        t0 = time.time()
        tot, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        g = torch.Generator().manual_seed(seed + state["epoch"])
        train_loader.sampler.sampler.generator = g
        aug_gen = torch.Generator(device=device).manual_seed(seed * 100003 + state["epoch"]) if augment else None
        for i, b in enumerate(train_loader):
            if phys is not None:
                b["phys"] = torch.from_numpy(phys["train"][b["index"].numpy()]).float()
            b = to_device(b, device)
            if augment:
                b = apply_corruptions(b, augment, data.grid.start, data.grid.step, aug_gen)
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                out = model(b)
            if loss_symmetry == "orbit_min":
                loss = orbit_min_loss(out, b["target_orbit"], b["target_mask"], loss_kind, weights) / accum
            else:
                loss = masked_loss(out, b["target"], b["target_mask"], loss_kind, weights) / accum
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {state['step']}")
            loss.backward()
            tot += float(loss.detach()) * accum * b["target"].shape[0]
            n += b["target"].shape[0]
            if (i + 1) % accum == 0:
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], clip)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["step"] += 1
                if max_steps and state["step"] >= total_steps:
                    break
        state["train_seconds"] += time.time() - t0
        val_df = predict(model, splits["val"], device, bs * 2, amp, None if phys is None else phys["val"])
        t = targets[0].name
        vm = evaluate_predictions(val_df, t, n_boot=0)["overall"] if len(val_df) else {}
        val_score = vm.get("mae", math.inf) if sel_metric == "val_mae" else vm.get("rmse", math.inf)
        state["epoch"] += 1
        epochs_this_call += 1
        rec = {"epoch": state["epoch"], "step": state["step"], "train_loss": tot / max(n, 1),
               "val_mae": vm.get("mae"), "val_rmse": vm.get("rmse"), "val_r2": vm.get("r2"),
               "lr": [gp["lr"] for gp in opt.param_groups], "epoch_seconds": time.time() - t0,
               "train_samples_per_s": n / max(time.time() - t0, 1e-9)}
        if hasattr(model, "layer_weights"):
            rec["layer_weights"] = model.layer_weights()
        state["history"].append(rec)
        improved = val_score < state["best"] - min_delta
        if improved:
            state["best"], state["best_epoch"], state["bad_epochs"] = val_score, state["epoch"], 0
            _save(ckpt_best, model, opt, sched, state)
        else:
            state["bad_epochs"] += 1
        _save(ckpt_last, model, opt, sched, state)
        pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
        print(f"  epoch {state['epoch']:3d} step {state['step']:6d} train_loss {rec['train_loss']:.5f} "
              f"val_mae {vm.get('mae', float('nan')):.6f} val_rmse {vm.get('rmse', float('nan')):.6f}"
              f"{' *' if improved else ''} ({rec['epoch_seconds']:.1f}s)", flush=True)
        if state["bad_epochs"] >= patience:
            print("  early stopping (validation)")
            break

    # Final evaluation with the best-validation checkpoint
    ck = torch.load(ckpt_best, map_location=device, weights_only=False)
    _load_trainable(model, ck["model_trainable"])
    results = {"best_epoch": state["best_epoch"], "best_val_score": state["best"], "selection_metric": sel_metric,
               "train_seconds": state["train_seconds"], "parameters": params,
               "peak_memory_mb": peak_memory_mb(device), "test_evaluated": False}
    n_boot = int(rcfg.get("n_boot", 1000))
    eval_splits = ["val"] + (["test"] if rcfg.get("evaluate_test", False) else [])
    for sp in eval_splits:
        t0 = time.time()
        df = predict(model, splits[sp], device, bs * 2, amp, None if phys is None else phys[sp])
        dt = time.time() - t0
        df.to_csv(run_dir / f"predictions_{sp}.csv", index=False)
        results[sp] = summarize(df, targets, n_boot)
        results[sp]["inference_samples_per_s"] = len(df) / max(dt, 1e-9)
        if sp == "test":
            results["test_evaluated"] = True
    if hasattr(model, "layer_weights"):
        results["layer_weights"] = model.layer_weights()
    atomic_write_json(run_dir / "results.json", results)
    return run_dir


def _trainable_state(model) -> dict:
    """Trainable parameters + all buffers/params of non-frozen modules (frozen backbone weights excluded)."""
    sd = model.state_dict()
    frozen = set()
    if hasattr(model, "backbone"):
        for n, p in model.backbone.named_parameters():
            if not p.requires_grad:
                frozen.add(f"backbone.{n}")
        for n, p in model.named_parameters():
            if n.startswith("learned.backbone.") and not p.requires_grad:
                frozen.add(n)
    return {k: v.detach().cpu() for k, v in sd.items() if k not in frozen}


def _load_trainable(model, sd: dict) -> None:
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]}")
    frozen_ok = all(k.startswith(("backbone.", "learned.backbone.")) for k in missing)
    if not frozen_ok:
        raise RuntimeError(f"Checkpoint is missing trainable keys: {[k for k in missing if 'backbone' not in k][:5]}")


def _save(path: Path, model, opt, sched, state) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model_trainable": _trainable_state(model), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "state": state,
                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}, tmp)
    tmp.replace(path)


def physics_features_for_splits(data: PairedXRDData, splits: dict, cfg: dict) -> dict[str, np.ndarray]:
    """Label-free physics features per split, cached on disk keyed by dataset identity."""
    from simxrd_ml.physics.alignment import FEATURE_NAMES, split_features
    from simxrd_ml.training.feature_cache import dataset_identity

    cdir = Path(cfg.get("training", {}).get("feature_cache", {}).get("dir") or project_root() / "cache" / "features")
    key = stable_hash({"physics": FEATURE_NAMES, "dataset": dataset_identity(data), "v": 2})[:16]
    out = {}
    for sp, ds in splits.items():
        f = cdir / f"physics_{key}_{sp}_{len(ds)}_{stable_hash(ds.rows.tolist())[:8]}.npy"
        if f.exists():
            out[sp] = np.load(f)
        else:
            out[sp] = split_features(ds, data.grid.values)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, out[sp])
    return out

"""Layer-wise sensitivity of (frozen) backbone representations to perturbation.

For each requested layer and each (ideal, perturbed) pair this computes, without storing full token tensors:

* ``rel_l2``      ||f(pert) - f(ideal)|| / ||f(ideal)||     (tokens flattened; pooled as is)
* ``cos``         cosine similarity between f(pert) and f(ideal)
* ``tok_peak_rho``  (token layers) Spearman correlation across tokens between the per-token change
                  ||Δ_t|| and the ideal pattern's peak content of that window (max intensity) — do changes
                  concentrate where the diffraction peaks are?
* probe features: mean over valid tokens of |Δ| and Δ per channel (2·D), or |Δ|, Δ for pooled.

Downstream: Spearman(rel_l2, strain_rms), the zero-strain floor, and a ridge **linear probe** per layer
(fit on train, alpha on val) that predicts the target from the probe features. The same analysis runs for
pretrained and randomly initialised backbones and for "raw" input windows (z-scored samples of the same
physical windows), so representation quality is judged against both chance-architecture and input baselines.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from simxrd_ml.evaluation.baselines import _ridge_fit, _ridge_predict
from simxrd_ml.evaluation.metrics import regression_metrics

TOKEN_LAYERS = ["local", "tokenizer"] + [f"block{i}" for i in range(1, 13)]
DEFAULT_LAYERS = ["raw"] + TOKEN_LAYERS + ["pooled"]


def _spearman_rows(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """Row-wise Spearman correlation of (B, T) tensors."""
    ra = a.argsort(1).argsort(1).double()
    rb = b.argsort(1).argsort(1).double()
    ra = ra - ra.mean(1, keepdim=True)
    rb = rb - rb.mean(1, keepdim=True)
    den = (ra.norm(dim=1) * rb.norm(dim=1)).clamp(min=1e-12)
    return ((ra * rb).sum(1) / den).numpy()


@torch.no_grad()
def raw_windows(bb, y: torch.Tensor) -> torch.Tensor | None:
    """z-scored samples of the backbone's physical windows (B, T, window) if the front-end is a WindowSampler."""
    from simxrd_ml.backbones.grid_adapters import WindowSampler

    front = getattr(bb, "front", None)
    if not isinstance(front, WindowSampler):
        return None  # native / naive tokenizers have no resampled physical windows
    return front(bb.normalizer(y))


@torch.no_grad()
def layer_statistics(bb, ds, layers=DEFAULT_LAYERS, batch_size: int = 32, device="cpu",
                     max_pairs: int | None = None, seed: int = 0) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Per-pair statistics (long frame: one row per pair x layer) and probe features {layer: (N, F)}."""
    bb = bb.eval().to(device)
    n = len(ds)
    idx = np.arange(n)
    if max_pairs is not None and n > max_pairs:
        idx = np.sort(np.random.default_rng(seed).choice(n, max_pairs, replace=False))
    enc_layers = tuple(lay for lay in layers if lay != "raw")
    valid = bb.token_valid.cpu()
    rows, probes = [], {lay: [] for lay in layers}
    for s in range(0, len(idx), batch_size):
        bi = idx[s:s + batch_size]
        b = ds[bi.tolist()]
        y0, y1 = b["ideal"].to(device), b["perturbed"].to(device)
        B = y0.shape[0]
        f = bb.encode(torch.cat([y0, y1]), enc_layers, stop_early=True)
        if "raw" in layers:
            rw = raw_windows(bb, torch.cat([y0, y1]))
            if rw is not None:
                f["raw"] = rw
        w0 = raw_windows(bb, y0)
        peak = w0.amax(-1).cpu() if w0 is not None else None  # z-space max per window ~ peak content
        for lay in layers:
            if lay not in f:
                continue
            a, c = f[lay][:B].float().cpu(), f[lay][B:].float().cpu()
            if a.dim() == 3:
                a, c = a[:, valid], c[:, valid]
            d = c - a
            rel = (d.flatten(1).norm(dim=1) / a.flatten(1).norm(dim=1).clamp(min=1e-12)).numpy()
            cos = torch.nn.functional.cosine_similarity(a.flatten(1), c.flatten(1), dim=1).numpy()
            if a.dim() == 3:
                tok_change = d.norm(dim=-1)
                rho = _spearman_rows(tok_change, peak[:, valid]) if peak is not None and peak.shape[1] == valid.numel() \
                    else np.full(B, np.nan)
                pf = torch.cat([d.abs().mean(1), d.mean(1)], 1)
            else:
                rho = np.full(B, np.nan)
                pf = torch.cat([d.abs(), d], 1)
            probes[lay].append(pf.numpy())
            for k in range(B):
                rows.append({"index": int(bi[k]), "layer": lay, "rel_l2": float(rel[k]), "cos": float(cos[k]),
                             "tok_peak_rho": float(rho[k])})
    frame = pd.DataFrame(rows)
    meta = ds.frame.iloc[idx].reset_index(drop=True)
    meta["index"] = idx
    for j, t in enumerate(ds.targets):
        meta[t.name] = np.where(ds.target_mask[idx, j], ds.target_values[idx, j], np.nan)
    frame = frame.merge(meta, on="index", how="left")
    return frame, {k: np.concatenate(v) for k, v in probes.items() if v}


def summarize_sensitivity(frame: pd.DataFrame, target: str = "strain_rms") -> pd.DataFrame:
    out = []
    for lay, d in frame.groupby("layer", sort=False):
        y = d[target].to_numpy(float)
        zero = np.abs(y) <= 1e-12
        nz = ~zero & np.isfinite(y)
        small = nz & (y < 1e-3)
        rec = {"layer": lay, "n": len(d),
               "rel_l2_mean": d["rel_l2"].mean(),
               "rel_l2_zero_strain": d.loc[zero, "rel_l2"].mean() if zero.any() else np.nan,
               "rel_l2_small_strain": d.loc[small, "rel_l2"].mean() if small.any() else np.nan,
               "cos_mean": d["cos"].mean(),
               "spearman_rel_l2_vs_target": spearmanr(d.loc[nz, "rel_l2"], y[nz]).correlation if nz.sum() > 2 else np.nan,
               "tok_peak_rho_mean": d["tok_peak_rho"].mean()}
        out.append(rec)
    return pd.DataFrame(out)


def linear_probes(feat_tr: dict, y_tr: np.ndarray, feat_va: dict, y_va: np.ndarray,
                  alphas=(1e-2, 1e-1, 1, 10, 100, 1000, 1e4), nonnegative: bool = True) -> pd.DataFrame:
    """Ridge probe per layer: standardized features, alpha chosen on validation MAE."""
    out = []
    for lay in feat_tr:
        if lay not in feat_va:
            continue
        Xtr, Xva = feat_tr[lay], feat_va[lay]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd < 1e-12] = 1.0
        Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd
        best = None
        for a in alphas:
            p = _ridge_predict(Zva, _ridge_fit(Ztr, y_tr, a))
            if nonnegative:
                p = np.clip(p, 0, None)
            m = regression_metrics(y_va, p)
            if best is None or m["mae"] < best["val_mae"]:
                best = {"layer": lay, "alpha": a, "val_mae": m["mae"], "val_rmse": m["rmse"], "val_r2": m["r2"],
                        "n_features": Xtr.shape[1]}
        out.append(best)
    return pd.DataFrame(out)

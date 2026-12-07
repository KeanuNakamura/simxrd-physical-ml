"""Metrics in physical (original) units, grouped analyses and structure-level bootstrap.

Samples belonging to the same crystal structure are correlated (Production DB v1: 30 per structure), so all
confidence intervals resample **structures** (cluster bootstrap), never individual patterns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from simxrd_ml.data.synthetic import rms_band


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.size == 0:
        return {"n": 0}
    e = p - y
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "n": int(y.size),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "r2": float(1 - np.sum(e**2) / ss_tot) if ss_tot > 0 else float("nan"),
        "bias": float(np.mean(e)),
        "median_ae": float(np.median(np.abs(e))),
        "pred_std": float(np.std(p)),
        "true_std": float(np.std(y)),
        "n_negative_pred": int(np.sum(p < 0)),
    }


def cluster_bootstrap(df: pd.DataFrame, fn, group: str = "structure_index", n_boot: int = 1000, seed: int = 0,
                      alpha: float = 0.05) -> dict:
    """Percentile CI of fn(df_resampled) resampling groups with replacement."""
    groups = df[group].to_numpy()
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by = [np.nonzero(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([idx_by[g] for g in pick])
        vals.append(fn(df.iloc[rows]))
    vals = np.asarray(vals, float)
    return {"estimate": float(fn(df)), "ci_low": float(np.quantile(vals, alpha / 2)),
            "ci_high": float(np.quantile(vals, 1 - alpha / 2)), "n_boot": n_boot, "n_groups": int(len(uniq))}


def paired_difference_bootstrap(df_a: pd.DataFrame, df_b: pd.DataFrame, target: str, n_boot: int = 2000,
                                seed: int = 0) -> dict:
    """MAE(a) - MAE(b) on the same samples with structure-level resampling (negative = a better)."""
    m = df_a[["xrd_row", "structure_index", f"{target}_true", f"{target}_pred"]].merge(
        df_b[["xrd_row", f"{target}_pred"]], on="xrd_row", suffixes=("_a", "_b"))
    m["d"] = np.abs(m[f"{target}_pred_a"] - m[f"{target}_true"]) - np.abs(m[f"{target}_pred_b"] - m[f"{target}_true"])
    return cluster_bootstrap(m, lambda d: d["d"].mean(), n_boot=n_boot, seed=seed)


def evaluate_predictions(df: pd.DataFrame, target: str, n_boot: int = 1000, seed: int = 0,
                         group_cols=("crystal_system", "deformation_mode", "rms_group")) -> dict:
    """All scalar metrics for one target from a predictions frame (columns <target>_true / <target>_pred)."""
    y, p = df[f"{target}_true"].to_numpy(float), df[f"{target}_pred"].to_numpy(float)
    ok = np.isfinite(y)
    df = df[ok]
    y, p = y[ok], p[ok]
    out: dict = {"overall": regression_metrics(y, p)}
    if len(df) == 0:
        return out
    abs_err = np.abs(p - y)
    per_s = pd.DataFrame({"s": df["structure_index"].to_numpy(), "ae": abs_err}).groupby("s")["ae"].mean()
    out["structure_macro_mae"] = float(per_s.mean())
    out["structure_mae_quantiles"] = {q: float(per_s.quantile(q)) for q in (0.1, 0.5, 0.9)}
    if n_boot > 0:
        out["bootstrap"] = {
            "mae": cluster_bootstrap(df.assign(_ae=abs_err), lambda d: d["_ae"].mean(), n_boot=n_boot, seed=seed),
            "rmse": cluster_bootstrap(df.assign(_se=(p - y) ** 2), lambda d: float(np.sqrt(d["_se"].mean())),
                                      n_boot=n_boot, seed=seed),
        }
    if target == "strain_rms":
        bands = rms_band(y)
        df = df.assign(rms_band_eval=bands)
        group_cols = tuple(c for c in group_cols if c != "rms_group") + ("rms_band_eval",)
        zero = np.abs(y) <= 1e-12
        if zero.any():
            out["exact_zero"] = {"n": int(zero.sum()), "mean_pred": float(p[zero].mean()),
                                 "mae": float(np.abs(p[zero]).mean()), "frac_pred_below_1e-4": float(np.mean(p[zero] < 1e-4))}
    for col in group_cols:
        if col in df.columns:
            g = {}
            for k, d in df.groupby(col):
                g[str(k)] = regression_metrics(d[f"{target}_true"], d[f"{target}_pred"])
                g[str(k)]["n_structures"] = int(d["structure_index"].nunique())
            out[f"by_{col}"] = g
    return out


def gaussian_nll(y: np.ndarray, mu: np.ndarray, var: np.ndarray) -> float:
    return float(np.mean(0.5 * (np.log(2 * np.pi * var) + (y - mu) ** 2 / var)))


def uncertainty_metrics(y: np.ndarray, mu: np.ndarray, var: np.ndarray, levels=(0.5, 0.8, 0.9, 0.95)) -> dict:
    """Calibration of Gaussian predictive distributions (physical units)."""
    y, mu, var = map(lambda a: np.asarray(a, float), (y, mu, var))
    sd = np.sqrt(var)
    z = np.abs(y - mu) / sd
    cov = {}
    for lv in levels:
        q = norm.ppf(0.5 + lv / 2)
        cov[str(lv)] = {"empirical": float(np.mean(z <= q)), "mean_width": float(np.mean(2 * q * sd))}
    rho = spearmanr(np.abs(y - mu), sd).correlation if (y.size > 2 and np.ptp(sd) > 0) else float("nan")
    return {"nll": gaussian_nll(y, mu, var), "coverage": cov, "spearman_abs_err_vs_sd": float(rho),
            "mean_sd": float(sd.mean())}

"""Non-learned and lightly fitted physical baselines for paired-pattern targets.

All baselines see the same information as the neural models (ideal + perturbed pattern on the dataset grid).
Fitted baselines are fit on the **training split**; their single hyperparameter (ridge alpha) is chosen on the
**validation split**; the test split is only scored when explicitly requested.

Baselines
---------
* ``train_mean`` / ``train_median``          constant predictors (floor every model must beat)
* ``global_abs_eps``                         |ε*| from the global Bragg-warp scan (no fitting, strain_rms only)
* ``peak_eps_rms``                           weighted RMS of matched-peak plane strains (no fitting, strain_rms only)
* ``bragg_fit_abs``                          |ε| from the Δ2θ = -2ε tanθ least-squares fit (no fitting, strain_rms only)
* ``global_abs_eps_calibrated``              y ≈ a·|ε*| + b fit on train (1-D least squares)
* ``ridge_physics``                          ridge regression on all standardized physics features, alpha on val
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simxrd_ml.physics.alignment import FEATURE_NAMES

ZERO_PARAM = {"global_abs_eps": "global_abs_eps", "peak_eps_rms": "peak_eps_rms", "bragg_fit_abs": "bragg_fit_eps"}
BASE_COLS = ("xrd_row", "structure_index", "ideal_xrd_row", "split", "mp_id", "crystal_system", "deformation_mode",
             "rms_group", "sample_in_structure")


def base_frame(ds) -> pd.DataFrame:
    return ds.frame[[c for c in BASE_COLS if c in ds.frame.columns]].reset_index(drop=True).copy()


def _ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    Xa = np.hstack([X, np.ones((len(X), 1))])
    reg = alpha * np.eye(Xa.shape[1])
    reg[-1, -1] = 0.0  # do not penalize the intercept
    return np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y)


def _ridge_predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return X @ w[:-1] + w[-1]


def _feature_transform(F: np.ndarray) -> np.ndarray:
    # signed log-magnitude companions help a linear model with heavy-tailed strain features
    return np.hstack([F, np.sign(F) * np.log1p(np.abs(F) * 1e3)])


def run_physics_baselines(splits: dict, feats: dict[str, np.ndarray], targets, eval_splits=("val",),
                          alphas=(1e-3, 1e-2, 1e-1, 1, 10, 100, 1000)) -> dict[str, dict[str, pd.DataFrame]]:
    """Returns {baseline_name: {split: predictions frame}} using <target>_true / <target>_pred columns."""
    tr = splits["train"]
    out: dict[str, dict[str, pd.DataFrame]] = {}

    def frame(sp: str) -> pd.DataFrame:
        df = base_frame(splits[sp])
        for j, t in enumerate(targets):
            df[f"{t.name}_true"] = np.where(splits[sp].target_mask[:, j], splits[sp].target_values[:, j], np.nan)
        return df

    # constants
    for name, fn in (("train_mean", np.mean), ("train_median", np.median)):
        out[name] = {}
        for sp in eval_splits:
            df = frame(sp)
            for j, t in enumerate(targets):
                m = tr.target_mask[:, j]
                df[f"{t.name}_pred"] = float(fn(tr.target_values[m, j])) if m.any() else np.nan
            out[name][sp] = df

    # zero-parameter physical estimators (strain_rms only)
    names = [t.name for t in targets]
    if "strain_rms" in names:
        for name, col in ZERO_PARAM.items():
            k = FEATURE_NAMES.index(col)
            out[name] = {}
            for sp in eval_splits:
                df = frame(sp)
                for t in targets:
                    df[f"{t.name}_pred"] = np.abs(feats[sp][:, k]) if t.name == "strain_rms" else np.nan
                out[name][sp] = df
        # 1-D calibration fit on train
        k = FEATURE_NAMES.index("global_abs_eps")
        j = names.index("strain_rms")
        m = tr.target_mask[:, j]
        A = np.stack([feats["train"][m, k], np.ones(m.sum())], 1)
        coef, *_ = np.linalg.lstsq(A, tr.target_values[m, j], rcond=None)
        out["global_abs_eps_calibrated"] = {}
        for sp in eval_splits:
            df = frame(sp)
            for t in targets:
                df[f"{t.name}_pred"] = (coef[0] * feats[sp][:, k] + coef[1]) if t.name == "strain_rms" else np.nan
            out["global_abs_eps_calibrated"][sp] = df

    # ridge on all features: standardize with train statistics, choose alpha on validation MAE
    Xtr = _feature_transform(feats["train"])
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-12] = 1.0

    def z(F):
        return (_feature_transform(F) - mu) / sd

    out["ridge_physics"] = {sp: frame(sp) for sp in eval_splits}
    chosen = {}
    for j, t in enumerate(targets):
        m = tr.target_mask[:, j]
        if not m.any():
            continue
        mv = splits["val"].target_mask[:, j]
        best = (np.inf, None, None)
        for a in alphas:
            w = _ridge_fit(z(feats["train"])[m], tr.target_values[m, j], a)
            pv = _ridge_predict(z(feats["val"])[mv], w)
            if t.constraint == "nonnegative":
                pv = np.clip(pv, 0, None)
            mae = float(np.mean(np.abs(pv - splits["val"].target_values[mv, j])))
            if mae < best[0]:
                best = (mae, a, w)
        chosen[t.name] = best[1]
        for sp in eval_splits:
            p = _ridge_predict(z(feats[sp]), best[2])
            if t.constraint == "nonnegative":
                p = np.clip(p, 0, None)
            out["ridge_physics"][sp][f"{t.name}_pred"] = p
    for df in out["ridge_physics"].values():
        df.attrs["alpha"] = chosen
    return out

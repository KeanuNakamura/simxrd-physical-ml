"""Label-free physical comparison of an ideal and a perturbed pattern on the same 2θ grid.

Information setting: these methods see exactly what the neural models see (the two patterns and the 2θ grid
+ wavelength-free Bragg geometry). They use no crystallographic indexing, no lattice matrices, no labels.

* ``global_scan``: best uniform plane strain ε* maximizing the correlation between the perturbed pattern and the
  ideal pattern warped by sin θ' = sin θ / (1 + ε) (exact Bragg scaling), sub-grid refined by a parabola.
  Under pure hydrostatic strain |ε*| ≈ strain_rms. Under anisotropic strain ε* is an intensity-weighted mean
  plane strain and |ε*| underestimates the axis RMS.
* ``regional_scan``: the same in R angular regions → spread of local effective strains (anisotropy proxy).
* ``match_peaks``: robust peak matching. Peaks of the ideal pattern (prominence-filtered, overlapped peaks
  rejected) are located in the perturbed pattern within the maximal Bragg shift window; each match gives an
  exact plane strain ε_hkl = sin θ0 / sin θ1 - 1 and a confidence (local profile correlation).
* ``bragg_fit``: weighted least squares of Δ(2θ) = -2 ε tan θ on matched peaks (hydrostatic estimate).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, peak_widths

FEATURE_NAMES = [
    "global_eps", "global_abs_eps", "global_corr", "global_corr_gain",
    "reg_eps_mean", "reg_eps_std", "reg_eps_absmax", "reg_eps_rms", "reg_corr_min",
    "peak_n", "peak_eps_wmean", "peak_eps_rms", "peak_eps_std", "peak_eps_absmax", "peak_eps_q10", "peak_eps_q90",
    "peak_conf_mean", "bragg_fit_eps", "bragg_fit_resid",
    "width_ratio_mean", "intensity_l1", "pattern_corr", "pattern_l2_rel",
]


def _norm(y: np.ndarray) -> np.ndarray:
    m = y.max()
    return y / m if m > 0 else y


def _sin_theta(x: np.ndarray) -> np.ndarray:
    return np.sin(np.deg2rad(x) / 2.0)


def warp_bank(x: np.ndarray, y: np.ndarray, eps_grid: np.ndarray) -> np.ndarray:
    """(n_eps, n) ideal patterns as they would appear under uniform plane strain eps (linear interpolation)."""
    s = _sin_theta(x)[None, :] * (1.0 + eps_grid[:, None])
    src = np.where(s <= 1, np.rad2deg(2 * np.arcsin(np.clip(s, -1, 1))), np.inf)
    return np.interp(src, x, y, left=0.0, right=0.0)


def _corr_rows(bank: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    if mask is not None:
        bank, target = bank[:, mask], target[mask]
    b = bank - bank.mean(1, keepdims=True)
    t = target - target.mean()
    den = np.linalg.norm(b, axis=1) * np.linalg.norm(t)
    return np.where(den > 0, b @ t / np.maximum(den, 1e-30), 0.0)


def _refine(eps_grid: np.ndarray, c: np.ndarray) -> tuple[float, float]:
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        d = float(np.clip(d, -1, 1))
        return float(eps_grid[i] + d * (eps_grid[1] - eps_grid[0])), float(y1 - 0.25 * (y0 - y2) * d)
    return float(eps_grid[i]), float(c[i])


def default_eps_grid(max_eps: float = 0.02, step: float = 5e-5) -> np.ndarray:
    return np.arange(-max_eps, max_eps + step / 2, step)


def global_scan(x, ideal, pert, eps_grid=None, bank=None) -> dict:
    eps_grid = default_eps_grid() if eps_grid is None else eps_grid
    yi, yp = _norm(np.sqrt(np.clip(ideal, 0, None))), _norm(np.sqrt(np.clip(pert, 0, None)))  # sqrt tempers dominance
    bank = warp_bank(x, yi, eps_grid) if bank is None else bank
    c = _corr_rows(bank, yp)
    e, cmax = _refine(eps_grid, c)
    c0 = c[np.argmin(np.abs(eps_grid))]
    return {"eps": e, "corr": cmax, "corr_gain": cmax - c0, "bank": bank, "eps_grid": eps_grid}


def regional_scan(x, pert, bank, eps_grid, n_regions: int = 6) -> tuple[np.ndarray, np.ndarray]:
    yp = _norm(np.sqrt(np.clip(pert, 0, None)))
    edges = np.linspace(x[0], x[-1], n_regions + 1)
    eps, corr = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b)
        if yp[m].max() < 0.05:  # nothing to align in this region
            continue
        c = _corr_rows(bank, yp, m)
        e, cm = _refine(eps_grid, c)
        eps.append(e)
        corr.append(cm)
    return np.array(eps), np.array(corr)


def _centroid(x, y, i, half):
    lo, hi = max(i - half, 0), min(i + half + 1, len(y))
    w = np.clip(y[lo:hi] - 0.5 * y[i], 0, None)  # upper half of the peak
    return float((x[lo:hi] * w).sum() / w.sum()) if w.sum() > 0 else float(x[i])


def match_peaks(x, ideal, pert, max_eps: float = 0.02, prominence: float = 0.02, min_sep_fwhm: float = 1.5) -> dict:
    yi, yp = _norm(ideal), _norm(pert)
    step = float(np.mean(np.diff(x)))
    pk, props = find_peaks(yi, prominence=prominence)
    if pk.size == 0:
        return {"eps": np.zeros(0), "conf": np.zeros(0), "tt": np.zeros(0), "shift": np.zeros(0), "width_ratio": np.zeros(0)}
    fw_i = peak_widths(yi, pk, rel_height=0.5)[0]
    keep = np.ones(pk.size, bool)
    d = np.diff(pk)
    close = d < min_sep_fwhm * np.maximum(fw_i[:-1], fw_i[1:])
    keep[:-1] &= ~close
    keep[1:] &= ~close
    eps, conf, tts, shifts, wr = [], [], [], [], []
    for i, ok in zip(pk, keep):
        if not ok:
            continue
        tt0 = _centroid(x, yi, i, max(2, int(fw_i[np.searchsorted(pk, i)])))
        th = np.deg2rad(tt0) / 2
        max_shift = np.rad2deg(2 * max_eps * np.tan(th)) + 2 * step
        win = (x >= tt0 - max_shift) & (x <= tt0 + max_shift)
        if win.sum() < 3:
            continue
        j = np.nonzero(win)[0][np.argmax(yp[win])]
        if j == 0 or j == len(x) - 1 or yp[j] < yp[j - 1] or yp[j] < yp[j + 1]:
            continue  # window maximum is not a local peak (edge of the search window)
        if yp[j] < 0.25 * yi[i]:
            continue  # peak lost (intensity change / overlap) -> no match
        half = max(2, int(fw_i[np.searchsorted(pk, i)]))
        tt1 = _centroid(x, yp, j, half)
        lo, hi = max(i - half, 0), min(i + half + 1, len(x))
        lo1, hi1 = j - (i - lo), j + (hi - i)
        if lo1 < 0 or hi1 > len(x):
            continue
        a, b = yi[lo:hi], yp[lo1:hi1]
        c = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0
        eps.append(np.sin(np.deg2rad(tt0) / 2) / np.sin(np.deg2rad(tt1) / 2) - 1.0)
        conf.append(max(c, 0.0) * yi[i])
        tts.append(tt0)
        shifts.append(tt1 - tt0)
        fw_p = peak_widths(yp, [j], rel_height=0.5)[0][0]
        wr.append(fw_p / max(fw_i[np.searchsorted(pk, i)], 1e-6))
    return {"eps": np.array(eps), "conf": np.array(conf), "tt": np.array(tts), "shift": np.array(shifts),
            "width_ratio": np.array(wr)}


def bragg_fit(tt: np.ndarray, shift: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    if tt.size == 0:
        return 0.0, 0.0
    xr = -2.0 * np.tan(np.deg2rad(tt) / 2)
    yr = np.deg2rad(shift)
    den = np.sum(w * xr * xr)
    e = float(np.sum(w * xr * yr) / den) if den > 0 else 0.0
    resid = float(np.sqrt(np.sum(w * (yr - e * xr) ** 2) / max(np.sum(w), 1e-12)))
    return e, resid


def pair_features(x: np.ndarray, ideal: np.ndarray, pert: np.ndarray, bank_cache: dict | None = None,
                  key=None, eps_grid: np.ndarray | None = None) -> np.ndarray:
    """Feature vector (len(FEATURE_NAMES)) for one pair. ``bank_cache`` reuses the warp bank per reference."""
    eps_grid = default_eps_grid() if eps_grid is None else eps_grid
    bank = bank_cache.get(key) if (bank_cache is not None and key is not None) else None
    g = global_scan(x, ideal, pert, eps_grid, bank)
    if bank_cache is not None and key is not None:
        bank_cache[key] = g["bank"]
    reps, rcorr = regional_scan(x, pert, g["bank"], eps_grid)
    m = match_peaks(x, ideal, pert)
    pe, pc = m["eps"], m["conf"]
    w = pc if pc.sum() > 0 else np.ones_like(pe)
    bf, br = bragg_fit(m["tt"], m["shift"], w)
    yi, yp = _norm(ideal), _norm(pert)
    f = [
        g["eps"], abs(g["eps"]), g["corr"], g["corr_gain"],
        reps.mean() if reps.size else 0.0, reps.std() if reps.size else 0.0,
        np.abs(reps).max() if reps.size else 0.0, np.sqrt(np.mean(reps**2)) if reps.size else 0.0,
        rcorr.min() if rcorr.size else 0.0,
        float(pe.size), float(np.sum(w * pe) / np.sum(w)) if pe.size else 0.0,
        float(np.sqrt(np.sum(w * pe**2) / np.sum(w))) if pe.size else 0.0,
        float(pe.std()) if pe.size else 0.0, float(np.abs(pe).max()) if pe.size else 0.0,
        float(np.quantile(pe, 0.1)) if pe.size else 0.0, float(np.quantile(pe, 0.9)) if pe.size else 0.0,
        float(pc.mean()) if pc.size else 0.0, bf, br,
        float(np.mean(m["width_ratio"])) if m["width_ratio"].size else 1.0,
        float(np.abs(yp - yi).mean()), float(np.corrcoef(yi, yp)[0, 1]) if yi.std() > 0 and yp.std() > 0 else 0.0,
        float(np.linalg.norm(yp - yi) / max(np.linalg.norm(yi), 1e-12)),
    ]
    return np.asarray(f, dtype=np.float64)


def split_features(ds, x: np.ndarray, batch: int = 256, progress: bool = False) -> np.ndarray:
    """Physics features for every sample of a PairedSplit (reuses warp banks per reference pattern)."""
    out = np.zeros((len(ds), len(FEATURE_NAMES)))
    cache: dict = {}
    order = np.argsort(ds.ideal_rows, kind="stable")  # group by reference to bound the bank cache
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        b = ds[idx.tolist()]
        for k, i in enumerate(idx):
            key = int(b["ideal_row"][k])
            if key not in cache:
                cache.clear()
            out[i] = pair_features(x, b["ideal"][k].double().numpy(), b["perturbed"][k].double().numpy(), cache, key)
        if progress:
            print(f"  physics features {min(s + batch, len(order))}/{len(order)}", flush=True)
    return out

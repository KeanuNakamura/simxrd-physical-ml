"""Alternative solutions of a v2 cell fit and their probabilities.

When two axes of the reference crystal are almost equivalent (a = 5.13, b = 5.13 A in a monoclinic cell), the deformed cell
with the two axes exchanged gives almost the same powder pattern. ``alternative_axes`` lists such re-indexings from the
lattice metric alone; the refinement fits each, and ``modes`` turns all fits of one pattern into distinct solutions with
posterior probabilities (Laplace evidence). Re-indexings that are exact symmetries of the crystal are the same solution.
"""

from __future__ import annotations

import itertools

import numpy as np


def _integer_rotations() -> np.ndarray:
    M = np.array(list(itertools.product((-1, 0, 1), repeat=9)), np.int64).reshape(-1, 3, 3)
    return M[np.round(np.linalg.det(M)).astype(int) == 1]


_ROT = _integer_rotations()


def alternative_axes(L0: np.ndarray, exact: np.ndarray, tol: float = 0.02) -> np.ndarray:
    """Re-indexings R (metric G -> R^T G R) that change the reference metric by less than ``tol`` (relative to its largest
    element), one per class of exact symmetry ``exact`` (m, 3, 3); the identity class comes first."""
    G = L0 @ L0.T
    d = np.abs(np.einsum("mji,jk,mkl->mil", _ROT, G, _ROT) - G).max((1, 2)) / np.abs(G).max()
    cand = _ROT[d < tol]
    cand = cand[np.argsort(d[d < tol], kind="stable")]
    sym = {np.rint(S).astype(np.int64).tobytes() for S in exact}
    reps = [np.eye(3, dtype=np.int64)]
    for R in cand:
        # the pattern of S^T G S equals that of G for an exact symmetry S, so R and R S are the same alternative
        if not any(np.rint(np.linalg.inv(r) @ R).astype(np.int64).tobytes() in sym for r in reps):
            reps.append(R)
    return np.stack(reps)


def cell_vector(G: np.ndarray) -> np.ndarray:
    """(..., 6) ln lengths and angles (rad) of metric tensors."""
    ln = np.sqrt(np.diagonal(G, axis1=-2, axis2=-1))
    c = np.stack([G[..., 1, 2] / (ln[..., 1] * ln[..., 2]), G[..., 0, 2] / (ln[..., 0] * ln[..., 2]),
                  G[..., 0, 1] / (ln[..., 0] * ln[..., 1])], -1)
    return np.concatenate([np.log(ln), np.arccos(np.clip(c, -1, 1))], -1)


def metric_of(L0: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Metric tensors of the cells theta (..., 6): ln length ratios and angle changes (rad) relative to L0."""
    v = cell_vector(L0 @ L0.T) + theta[..., :6]
    ln, c = np.exp(v[..., :3]), np.cos(v[..., 3:])
    G = ln[..., :, None] * ln[..., None, :]
    for (i, j), k in (((1, 2), 0), ((0, 2), 1), ((0, 1), 2)):
        G[..., i, j] = G[..., j, i] = G[..., i, j] * c[..., k]
    return G


def reindex(L0: np.ndarray, theta: np.ndarray, R: np.ndarray) -> np.ndarray:
    """theta (6,) after the re-indexing R."""
    return cell_vector(R.T @ metric_of(L0, theta) @ R) - cell_vector(L0 @ L0.T)


def modes(L0: np.ndarray, exact: np.ndarray, theta: np.ndarray, cov: np.ndarray, objective: np.ndarray,
          same: float = 1.5e-3) -> tuple[np.ndarray, np.ndarray]:
    """Distinct solutions among the fits (K, p) of one pattern: indices of the representative fits (best first) and their
    probabilities. Two fits are the same solution if their strain tensors, up to exact symmetry, differ by less than
    ``same`` (Frobenius norm). Evidence of a solution = exp(-objective) * sqrt(det cov)."""
    ok = np.flatnonzero(np.isfinite(objective))
    ld = np.array([np.linalg.slogdet(cov[k] / np.outer(s := np.sqrt(np.diag(cov[k])), s))[1] + 2 * np.log(s).sum() for k in ok])
    ev = -objective[ok] + 0.5 * ld
    order = np.argsort(-ev, kind="stable")
    Li = np.linalg.inv(L0)
    strain = lambda G: 0.5 * Li @ G @ Li.T  # noqa: E731
    keep, imgs = [], []
    for o in order:
        E = strain(metric_of(L0, theta[ok[o]].astype(float)))
        if any(np.sqrt(((im - E) ** 2).sum((-1, -2))).min() < same for im in imgs):
            continue
        G = metric_of(L0, theta[ok[o]].astype(float))
        imgs.append(strain(np.einsum("mji,jk,mkl->mil", exact, G, exact)))
        keep.append(o)
    p = np.exp(ev[keep] - ev[keep].max())
    return ok[keep], p / p.sum()

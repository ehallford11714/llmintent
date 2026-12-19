"""Causal abstraction that localizes: DAS subspaces and PLOT transport.

DAS learns a rotated subspace and scores interchange-intervention accuracy.
PLOT matches abstract and neural intervention signatures with optimal transport.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def _orthonormalize(M: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(M)
    return q


def interchange_subspace(
    base: np.ndarray,
    source: np.ndarray,
    rotation: np.ndarray,
    *,
    k: int = 1,
) -> np.ndarray:
    """Swap the first k rotated coordinates of base with those of source."""
    b = np.asarray(base, dtype=np.float64).reshape(-1)
    s = np.asarray(source, dtype=np.float64).reshape(-1)
    R = np.asarray(rotation, dtype=np.float64)
    zb = R.T @ b
    zs = R.T @ s
    zb[:k] = zs[:k]
    return R @ zb


def fit_das(
    base: np.ndarray,
    source: np.ndarray,
    labels: np.ndarray,
    *,
    k: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Distributed Alignment Search: recover a causal subspace by SVD of deltas.

    ``labels`` are high-level source labels. IIA is the fraction of patched
    examples whose linear readout matches the source label.
    """
    B = _as2d(base)
    S = _as2d(source)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if B.shape != S.shape or B.shape[0] != y.size:
        raise ValueError("base, source, and labels must align")
    delta = S - B
    # Principal counterfactual directions are the DAS initialization.
    _, _, vt = np.linalg.svd(delta, full_matrices=True)
    R = _orthonormalize(vt.T)
    readout = delta.mean(axis=0)
    readout = readout / max(float(np.linalg.norm(readout)), 1e-12)

    patched = np.stack([interchange_subspace(B[i], S[i], R, k=k) for i in range(len(B))])
    # High-level readout: sign of projection onto the mean counterfactual axis.
    pred = np.sign(patched @ readout)
    gold = np.sign(y)
    gold[gold == 0] = 1
    pred[pred == 0] = 1
    iia = float(np.mean(pred == gold))
    # Coordinate baseline: swap raw axis 0.
    coord = B.copy()
    coord[:, 0] = S[:, 0]
    coord_pred = np.sign(coord @ readout)
    coord_pred[coord_pred == 0] = 1
    coord_iia = float(np.mean(coord_pred == gold))
    return {
        "k": int(k),
        "iia": iia,
        "coordinate_iia": coord_iia,
        "localized": bool(iia >= 0.9 and iia >= coord_iia),
        "rotation": R,
        "seed": seed,
    }


def _sinkhorn(cost: np.ndarray, *, steps: int = 40, eps: float = 0.1) -> np.ndarray:
    K = np.exp(-cost / max(eps, 1e-6))
    K = np.clip(K, 1e-12, None)
    n, m = K.shape
    u = np.ones(n) / n
    v = np.ones(m) / m
    for _ in range(steps):
        u = 1.0 / np.clip(K @ v, 1e-12, None) / n
        v = 1.0 / np.clip(K.T @ u, 1e-12, None) / m
    return np.diag(u) @ K @ np.diag(v)


def plot_localize(
    abstract_effects: np.ndarray,
    neural_effects: np.ndarray,
) -> dict[str, Any]:
    """PLOT: optimal-transport coupling between abstract and neural interventions."""
    A = _as2d(abstract_effects)
    N = _as2d(neural_effects)
    cost = np.linalg.norm(A[:, None, :] - N[None, :, :], axis=-1)
    coupling = _sinkhorn(cost)
    match = coupling.argmax(axis=1)
    aligned = float(np.mean([int(match[i]) == i for i in range(min(len(match), N.shape[0]))]))
    best_site = int(np.argmax(coupling.sum(axis=0)))
    return {
        "coupling": coupling,
        "match": match.tolist(),
        "alignment": aligned,
        "best_site": best_site,
        "localized": bool(aligned >= 0.99),
    }


def run_localization_suite(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n, d = 32, 6
    # Causal variable lives on axis 2, not axis 0.
    base = rng.normal(size=(n, d))
    source = base.copy()
    labels = rng.choice([-1.0, 1.0], size=n)
    source[:, 2] = labels
    base[:, 2] = -labels
    das = fit_das(base, source, labels, k=1, seed=seed)

    abstract = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    neural = abstract + 0.01 * rng.normal(size=abstract.shape)
    plot = plot_localize(abstract, neural)
    checks = {"das": das["localized"], "plot": plot["localized"]}
    return {
        "schema": "llmintent.localize/v1",
        "checks": checks,
        "passed": all(checks.values()),
        "das": {k: v for k, v in das.items() if k != "rotation"},
        "plot": {k: v for k, v in plot.items() if k != "coupling"},
    }

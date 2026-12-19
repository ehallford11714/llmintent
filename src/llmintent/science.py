"""Foundational scientific methods for LLMIntent.

Causal abstraction, interchange, scrubbing, sparse dictionaries, Koopman/DMD,
information measures, PID, topology, system identification, and optimal control.
All routines operate on arrays so they can run offline or on captured residuals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"expected 1D or 2D array, got {arr.shape}")
    return arr


def _unit(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-12 else x


def interchange_intervention(
    base: np.ndarray,
    source: np.ndarray,
    indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Swap selected coordinates of ``base`` with ``source`` (interchange intervention)."""
    from mechcore.core.node import NodeRef
    from mechcore.interventions.ops import Patch

    out = np.asarray(base, dtype=np.float64)
    src = np.asarray(source, dtype=np.float64)
    if out.shape != src.shape:
        raise ValueError(f"shape mismatch {out.shape} vs {src.shape}")
    return Patch(
        target=NodeRef(component="custom", tensor="state"),
        source=src,
        indices=None if indices is None else tuple(int(i) for i in indices),
    ).apply(out)


def causal_scrubbing(
    activations: np.ndarray,
    circuit_indices: Sequence[int],
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Resample non-circuit coordinates from other rows; keep circuit coordinates fixed."""
    X = _as2d(activations).copy()
    n, d = X.shape
    circuit = set(int(i) for i in circuit_indices)
    rest = [i for i in range(d) if i not in circuit]
    if not rest or n < 2:
        return X
    gen = rng or np.random.default_rng(0)
    donor = gen.integers(0, n, size=n)
    # Avoid self-donors when possible.
    same = donor == np.arange(n)
    donor[same] = (donor[same] + 1) % n
    X[:, rest] = X[donor][:, rest]
    return X


def causal_abstraction_score(
    high_level: Sequence[Any],
    low_level: Sequence[Any],
) -> dict[str, float]:
    """Agreement between a high-level abstract model and low-level outcomes."""
    h = list(high_level)
    l = list(low_level)
    if len(h) != len(l) or not h:
        raise ValueError("high_level and low_level must be non-empty and the same length")
    match = sum(a == b for a, b in zip(h, l))
    acc = match / len(h)
    return {"n": float(len(h)), "agreement": float(acc), "faithful": float(acc >= 0.9)}


@dataclass
class SparseDictionary:
    """Top-k sparse autoencoder dictionary."""

    n_features: int
    k: int
    encoder: np.ndarray
    decoder: np.ndarray
    bias: np.ndarray
    reconstruction_mse: float = 0.0

    def encode(self, X: np.ndarray) -> np.ndarray:
        H = _as2d(X)
        pre = np.maximum(H @ self.encoder.T + self.bias, 0.0)
        if self.k >= pre.shape[1]:
            return pre
        idx = np.argpartition(pre, -self.k, axis=1)[:, -self.k :]
        codes = np.zeros_like(pre)
        rows = np.arange(pre.shape[0])[:, None]
        codes[rows, idx] = pre[rows, idx]
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return _as2d(codes) @ self.decoder

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(X))


def fit_sparse_dictionary(
    X: np.ndarray,
    *,
    n_features: int = 32,
    k: int = 4,
    steps: int = 250,
    lr: float = 0.05,
    seed: int = 0,
) -> SparseDictionary:
    """Fit a small top-k SAE by reconstruction gradient descent."""
    H = _as2d(X)
    n, d = H.shape
    rng = np.random.default_rng(seed)
    n_features = max(2, min(int(n_features), max(2, n * 2)))
    k = max(1, min(int(k), n_features))
    enc = rng.normal(0, 1.0 / np.sqrt(d), size=(n_features, d))
    dec = rng.normal(0, 1.0 / np.sqrt(n_features), size=(n_features, d))
    bias = np.zeros(n_features)
    for _ in range(int(steps)):
        pre = np.maximum(H @ enc.T + bias, 0.0)
        idx = np.argpartition(pre, -k, axis=1)[:, -k:]
        codes = np.zeros_like(pre)
        rows = np.arange(n)[:, None]
        codes[rows, idx] = pre[rows, idx]
        recon = codes @ dec
        err = recon - H
        # Decoder grad
        dec -= lr * (codes.T @ err) / n
        # Encoder grad through active pre-activations
        d_codes = err @ dec.T
        d_pre = d_codes * (pre > 0)
        # Zero inactive top-k complement
        mask = codes > 0
        d_pre = d_pre * mask
        enc -= lr * (d_pre.T @ H) / n
        bias -= lr * d_pre.mean(axis=0)
        # Keep decoder rows unit-ish
        norms = np.linalg.norm(dec, axis=1, keepdims=True)
        dec = dec / np.clip(norms, 1e-8, None)
    recon = SparseDictionary(n_features, k, enc, dec, bias).reconstruct(H)
    mse = float(np.mean((recon - H) ** 2))
    return SparseDictionary(n_features, k, enc, dec, bias, reconstruction_mse=mse)


def superposition_metrics(decoder: np.ndarray) -> dict[str, float]:
    """Feature superposition: mean absolute cosine and participation ratio."""
    W = _as2d(decoder)
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    U = W / np.clip(norms, 1e-12, None)
    gram = np.abs(U @ U.T)
    np.fill_diagonal(gram, 0.0)
    mean_cos = float(gram.mean()) if gram.size else 0.0
    s = np.linalg.svd(W, compute_uv=False)
    pr = float((s.sum() ** 2) / np.clip((s ** 2).sum(), 1e-12, None))
    return {
        "n_features": float(W.shape[0]),
        "dim": float(W.shape[1]),
        "mean_abs_cosine": mean_cos,
        "participation_ratio": pr,
        "overcomplete": float(W.shape[0] > W.shape[1]),
    }


def koopman_dmd(trajectories: np.ndarray, *, rank: int | None = None) -> dict[str, Any]:
    """Dynamic mode decomposition of residual trajectories ``(n, t, d)`` or ``(t, d)``."""
    X = np.asarray(trajectories, dtype=np.float64)
    if X.ndim == 2:
        X = X[None, ...]
    if X.ndim != 3 or X.shape[1] < 2:
        raise ValueError("trajectories must be (n, t, d) with t >= 2")
    x0 = X[:, :-1, :].reshape(-1, X.shape[-1]).T
    x1 = X[:, 1:, :].reshape(-1, X.shape[-1]).T
    U, S, Vt = np.linalg.svd(x0, full_matrices=False)
    r = int(rank or min(len(S), max(1, int((S > 1e-8).sum()))))
    U_r, S_r, V_r = U[:, :r], S[:r], Vt[:r].T
    A = U_r.T @ x1 @ V_r @ np.diag(1.0 / np.clip(S_r, 1e-12, None))
    eigvals, eigvecs = np.linalg.eig(A)
    return {
        "rank": r,
        "eigenvalues_real": [float(np.real(v)) for v in eigvals],
        "eigenvalues_imag": [float(np.imag(v)) for v in eigvals],
        "spectral_radius": float(np.max(np.abs(eigvals))) if eigvals.size else 0.0,
        "modes": eigvecs.real.tolist(),
    }


def _bin_codes(x: np.ndarray, bins: int = 8) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return v.astype(np.int64)
    edges = np.quantile(v, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    if edges.size < 2:
        return np.zeros(v.size, dtype=np.int64)
    return np.clip(np.digitize(v, edges[1:-1], right=False), 0, bins - 1)


def mutual_information(x: np.ndarray, y: np.ndarray, *, bins: int = 8) -> float:
    """Binned mutual information in nats."""
    xb = _bin_codes(x, bins)
    yb = _bin_codes(y, bins)
    n = xb.size
    if n == 0:
        return 0.0
    joint = np.zeros((int(xb.max()) + 1, int(yb.max()) + 1), dtype=np.float64)
    for a, b in zip(xb, yb):
        joint[a, b] += 1.0
    joint /= n
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(joint > 0, joint / np.clip(px * py, 1e-18, None), 1.0)
        mi = float(np.sum(joint * np.log(np.clip(ratio, 1e-18, None))))
    return max(mi, 0.0)


def partial_information_decomposition(
    s1: np.ndarray,
    s2: np.ndarray,
    target: np.ndarray,
    *,
    bins: int = 6,
) -> dict[str, float]:
    """Williams-Beer I_min PID for two sources."""
    i1 = mutual_information(s1, target, bins=bins)
    i2 = mutual_information(s2, target, bins=bins)
    # Joint MI via concatenated codes
    a = _bin_codes(s1, bins)
    b = _bin_codes(s2, bins)
    joint_src = a * (int(b.max()) + 1) + b
    i12 = mutual_information(joint_src, target, bins=bins)
    # I_min redundancy: min specific information approximated by min MI
    redundancy = min(i1, i2)
    unique1 = max(i1 - redundancy, 0.0)
    unique2 = max(i2 - redundancy, 0.0)
    synergy = max(i12 - unique1 - unique2 - redundancy, 0.0)
    return {
        "mi_s1": i1,
        "mi_s2": i2,
        "mi_joint": i12,
        "redundancy": redundancy,
        "unique_s1": unique1,
        "unique_s2": unique2,
        "synergy": synergy,
    }


def persistent_homology_h0(X: np.ndarray, *, max_points: int = 80) -> dict[str, Any]:
    """0-dimensional Vietoris-Rips persistence via union-find on pairwise distances."""
    H = _as2d(X)
    if H.shape[0] > max_points:
        H = H[:max_points]
    n = H.shape[0]
    if n == 0:
        return {"n": 0, "deaths": [], "max_death": 0.0}
    dmat = np.sqrt(np.maximum(((H[:, None, :] - H[None, :, :]) ** 2).sum(-1), 0.0))
    edges = [(float(dmat[i, j]), i, j) for i in range(n) for j in range(i + 1, n)]
    edges.sort()
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    deaths: list[float] = []
    for dist, i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
            deaths.append(dist)
            if len(deaths) == n - 1:
                break
    return {
        "n": n,
        "deaths": deaths,
        "max_death": float(max(deaths) if deaths else 0.0),
        "mean_death": float(np.mean(deaths) if deaths else 0.0),
    }


def system_identify(
    states: np.ndarray,
    *,
    ridge: float = 1e-3,
) -> dict[str, Any]:
    """Fit linear dynamics ``x_{t+1} ≈ A x_t`` on residual trajectories."""
    X = np.asarray(states, dtype=np.float64)
    if X.ndim == 2:
        X = X[None, ...]
    x0 = X[:, :-1, :].reshape(-1, X.shape[-1])
    x1 = X[:, 1:, :].reshape(-1, X.shape[-1])
    d = x0.shape[1]
    gram = x0.T @ x0 + float(ridge) * np.eye(d)
    A = np.linalg.solve(gram, x0.T @ x1).T
    pred = x0 @ A.T
    mse = float(np.mean((pred - x1) ** 2))
    return {"A": A, "mse": mse, "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A))))}


def optimal_control_direction(
    residuals: np.ndarray,
    target_delta: np.ndarray,
    *,
    ridge: float = 1e-3,
) -> np.ndarray:
    """Minimal-norm intervention whose linear effect matches ``target_delta``."""
    H = _as2d(residuals)
    delta = np.asarray(target_delta, dtype=np.float64).reshape(-1)
    # Use covariance as a local metric: delta ≈ Sigma w
    mu = H.mean(axis=0)
    C = H - mu
    sigma = (C.T @ C) / max(len(H), 1) + float(ridge) * np.eye(H.shape[1])
    w = np.linalg.solve(sigma, delta)
    return _unit(w)


def multi_component_mediation(
    treatment: np.ndarray,
    mediators: np.ndarray,
    outcome: np.ndarray,
) -> dict[str, Any]:
    """Linear multi-mediator decomposition: total, direct, and per-mediator indirect effects."""
    t = np.asarray(treatment, dtype=np.float64).reshape(-1, 1)
    M = _as2d(mediators)
    y = np.asarray(outcome, dtype=np.float64).reshape(-1, 1)
    n = t.shape[0]
    ones = np.ones((n, 1))
    # outcome ~ t
    bt = np.linalg.lstsq(np.hstack([ones, t]), y, rcond=None)[0]
    total = float(bt[1, 0])
    # mediators ~ t
    bm = np.linalg.lstsq(np.hstack([ones, t]), M, rcond=None)[0]
    a = bm[1]  # (k,)
    # outcome ~ t + M
    by = np.linalg.lstsq(np.hstack([ones, t, M]), y, rcond=None)[0]
    direct = float(by[1, 0])
    b = by[2:, 0]
    indirect = a * b
    return {
        "total": total,
        "direct": direct,
        "indirect_by_mediator": [float(v) for v in indirect],
        "indirect_total": float(indirect.sum()),
        "mediated_fraction": float(indirect.sum() / total) if abs(total) > 1e-12 else 0.0,
    }


def nonlinear_transport_map(
    source: np.ndarray,
    target: np.ndarray,
    *,
    hidden: int = 32,
    steps: int = 200,
    lr: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """One-hidden-layer map from source residuals to target residuals."""
    Xs = _as2d(source)
    Yt = _as2d(target)
    if Xs.shape[0] != Yt.shape[0]:
        raise ValueError("paired rows required")
    rng = np.random.default_rng(seed)
    ds, dt = Xs.shape[1], Yt.shape[1]
    h = max(4, int(hidden))
    W1 = rng.normal(0, 1 / np.sqrt(ds), size=(ds, h))
    b1 = np.zeros(h)
    W2 = rng.normal(0, 1 / np.sqrt(h), size=(h, dt))
    b2 = np.zeros(dt)
    for _ in range(int(steps)):
        z = np.tanh(Xs @ W1 + b1)
        pred = z @ W2 + b2
        err = pred - Yt
        n = Xs.shape[0]
        W2 -= lr * (z.T @ err) / n
        b2 -= lr * err.mean(axis=0)
        dz = (err @ W2.T) * (1 - z ** 2)
        W1 -= lr * (Xs.T @ dz) / n
        b1 -= lr * dz.mean(axis=0)
    z = np.tanh(Xs @ W1 + b1)
    pred = z @ W2 + b2
    mse = float(np.mean((pred - Yt) ** 2))
    linear = np.linalg.lstsq(Xs, Yt, rcond=None)[0]
    lin_mse = float(np.mean((Xs @ linear - Yt) ** 2))
    return {"mse": mse, "linear_mse": lin_mse, "improved": mse < lin_mse, "W1": W1, "W2": W2}


def reasoning_benchmark_score(
    predictions: Sequence[Any],
    gold: Sequence[Any],
) -> dict[str, float]:
    """Controlled accuracy / exact-match score for reasoning items."""
    if len(predictions) != len(gold) or not gold:
        raise ValueError("predictions and gold must be non-empty and aligned")
    hits = [float(p == g) for p, g in zip(predictions, gold)]
    return {"n": float(len(gold)), "accuracy": float(np.mean(hits))}


def monitor_shift_and_evasion(
    scores_id: np.ndarray,
    scores_ood: np.ndarray,
    scores_attack: np.ndarray | None = None,
    *,
    threshold: float | None = None,
) -> dict[str, float]:
    """Distribution-shift false-positive change and optional evasion rate."""
    sid = np.asarray(scores_id, dtype=np.float64).reshape(-1)
    sood = np.asarray(scores_ood, dtype=np.float64).reshape(-1)
    thr = float(np.quantile(sid, 0.95) if threshold is None else threshold)
    fpr_id = float(np.mean(sid >= thr))
    fpr_ood = float(np.mean(sood >= thr))
    out = {
        "threshold": thr,
        "fpr_id": fpr_id,
        "fpr_ood": fpr_ood,
        "shift_delta": fpr_ood - fpr_id,
    }
    if scores_attack is not None:
        satt = np.asarray(scores_attack, dtype=np.float64).reshape(-1)
        # Evasion: originally detectable ID-like attacks that fall below threshold
        out["evasion_rate"] = float(np.mean(satt < thr))
    return out


def kv_cache_summary(keys: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """Summarize a KV cache block ``(seq, heads, dim)`` or ``(seq, dim)``."""
    K = np.asarray(keys, dtype=np.float64)
    V = np.asarray(values, dtype=np.float64)
    return {
        "key_norm_mean": float(np.linalg.norm(K, axis=-1).mean()),
        "value_norm_mean": float(np.linalg.norm(V, axis=-1).mean()),
        "key_rank": float(np.linalg.matrix_rank(_as2d(K.reshape(-1, K.shape[-1])))),
        "value_rank": float(np.linalg.matrix_rank(_as2d(V.reshape(-1, V.shape[-1])))),
        "seq": float(K.shape[0]),
    }


def multimodal_alignment(
    language: np.ndarray,
    other: np.ndarray,
) -> dict[str, float]:
    """Linear CKA-style alignment between language and vision/audio/action streams."""
    X = _as2d(language)
    Y = _as2d(other)
    n = min(X.shape[0], Y.shape[0])
    X, Y = X[:n], Y[:n]
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    hsic = float(np.linalg.norm(X.T @ Y, ord="fro") ** 2)
    nx = float(np.linalg.norm(X.T @ X, ord="fro"))
    ny = float(np.linalg.norm(Y.T @ Y, ord="fro"))
    cka = hsic / max(nx * ny, 1e-12)
    return {"n": float(n), "linear_cka": float(cka)}


def discover_functional_modules(
    layer_activity: np.ndarray,
    *,
    n_modules: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Cluster layers by activity profiles without a biological prior."""
    A = _as2d(layer_activity)
    # A: (n_layers, n_features) or (n_samples, n_layers) — treat rows as units
    rng = np.random.default_rng(seed)
    k = max(1, min(int(n_modules), A.shape[0]))
    centers = A[rng.choice(A.shape[0], size=k, replace=False)].copy()
    labels = np.zeros(A.shape[0], dtype=np.int64)
    for _ in range(25):
        dist = ((A[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = dist.argmin(axis=1)
        for i in range(k):
            members = A[labels == i]
            if len(members):
                centers[i] = members.mean(axis=0)
    return {
        "labels": labels.tolist(),
        "n_modules": k,
        "inertia": float(sum(((A[i] - centers[labels[i]]) ** 2).sum() for i in range(A.shape[0]))),
    }


def agent_trajectory_stats(actions: Sequence[str], rewards: Sequence[float] | None = None) -> dict[str, Any]:
    """Long-running independent agent trajectory summary."""
    acts = [str(a) for a in actions]
    switches = sum(acts[i] != acts[i - 1] for i in range(1, len(acts)))
    out: dict[str, Any] = {
        "n_steps": len(acts),
        "unique_actions": len(set(acts)),
        "switch_rate": float(switches / max(len(acts) - 1, 1)),
    }
    if rewards is not None:
        r = np.asarray(list(rewards), dtype=np.float64)
        out["return"] = float(r.sum())
        out["mean_reward"] = float(r.mean()) if r.size else 0.0
    return out

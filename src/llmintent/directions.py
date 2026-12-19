"""Read vs. Write direction dissociation, pooling, and cross-model transfer laws.

References:
- "Do Probing and Steering Favor the Same Directions Within and Across Language Models?"
  (arXiv:2611.19499, Nov 14, 2026)
- "Probing and Steering for Safety-Relevant Behaviours in Large Language Models"
  (arXiv:2610.30363, Oct 21, 2026)

Key geometric result:
The one-parameter regularized Fisher discriminant family

    w_lambda ∝ (Sigma_W + lambda * I)^{-1} (mu_1 - mu_0),   lambda = lambda_tau * tau

where ``tau = tr(Sigma_W) / d``, continuously connects:
- **Read (probe) end** (small ``lambda_tau``): covariance-adjusted LDA direction maximizing AUROC.
- **Write (steering) end** (large ``lambda_tau``): mean-difference direction ``Delta mu`` minimizing
  off-target side effects when added back into the residual stream.

Cross-model transfer obeys distinct laws:
- Steering law (forward displacement): ``delta_{A->B} = M_{A->B} delta_A``
- Probe law (pullback functional):     ``w_{A->B}     = M_{B->A}^T w_A``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


DEFAULT_LAMBDAS_TAU: tuple[float, ...] = (0.01, 0.05, 0.25, 1.0, 5.0, 25.0, 100.0, 1e4)


def _unit(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-12 else x


def pool_sequence_activations(
    H_seq: np.ndarray,
    *,
    mode: str = "last",
    attention_query: np.ndarray | None = None,
) -> np.ndarray:
    """Pool ``(n_samples, seq_len, hidden)`` activations into ``(n_samples, hidden)``.

    Supports ``last``, ``mean``, ``max_norm``, and ``learned_attention`` (softmax
    weights over token positions scored by ``attention_query``).
    """
    arr = np.asarray(H_seq, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D activations, got shape {arr.shape}")
    if mode == "last":
        return arr[:, -1, :]
    if mode == "mean":
        return arr.mean(axis=1)
    if mode == "max_norm":
        norms = np.linalg.norm(arr, axis=-1)
        idx = np.argmax(norms, axis=1)
        return arr[np.arange(arr.shape[0]), idx, :]
    if mode == "learned_attention":
        q = _unit(attention_query) if attention_query is not None else _unit(arr.mean(axis=(0, 1)))
        scores = np.einsum("btd,d->bt", arr, q)
        scores = scores - scores.max(axis=1, keepdims=True)
        w = np.exp(np.clip(scores, -40.0, 40.0))
        w = w / np.clip(w.sum(axis=1, keepdims=True), 1e-12, None)
        return np.einsum("bt,btd->bd", w, arr)
    raise ValueError(f"Unknown pooling mode: {mode!r}")


@dataclass
class DiscriminantFamily:
    """One-parameter family of directions from covariance-adjusted probe to mean-diff steering."""

    lambdas_tau: list[float]
    directions: dict[float, np.ndarray]  # lambda_tau -> unit vector (d,)
    delta_mu: np.ndarray  # raw mean difference (mu_1 - mu_0)
    mu_0: np.ndarray
    mu_1: np.ndarray
    tau: float  # tr(Sigma_W) / d
    pooling: str = "last"

    @property
    def mean_diff_direction(self) -> np.ndarray:
        return _unit(self.delta_mu)

    @property
    def probe_end_direction(self) -> np.ndarray:
        return self.directions[min(self.lambdas_tau)]

    def get(self, lambda_tau: float) -> np.ndarray:
        return self.directions[lambda_tau]

    def score_probe(self, H: np.ndarray, lambda_tau: float) -> np.ndarray:
        w = self.directions[lambda_tau]
        return np.asarray(H, dtype=np.float64) @ w

    def to_dict(self) -> dict:
        return {
            "lambdas_tau": list(self.lambdas_tau),
            "tau": round(self.tau, 6),
            "pooling": self.pooling,
            "dim": int(self.delta_mu.size),
            "probe_vs_meandiff_cosine": round(
                float(np.dot(self.probe_end_direction, self.mean_diff_direction)), 4
            ),
        }


@dataclass
class ReadWriteSelection:
    """Selected separate read (detection) and write (steering) directions."""

    read_lambda_tau: float
    write_lambda_tau: float
    read_direction: np.ndarray
    write_direction: np.ndarray
    read_auroc_by_lambda: dict[float, float]
    write_score_by_lambda: dict[float, float]
    read_write_cosine: float
    dissociated: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "read_lambda_tau": self.read_lambda_tau,
            "write_lambda_tau": self.write_lambda_tau,
            "read_auroc_by_lambda": {str(k): round(v, 4) for k, v in self.read_auroc_by_lambda.items()},
            "write_score_by_lambda": {str(k): round(v, 4) for k, v in self.write_score_by_lambda.items()},
            "read_write_cosine": round(self.read_write_cosine, 4),
            "dissociated": self.dissociated,
            "notes": list(self.notes),
        }


def fit_discriminant_family(
    H: np.ndarray,
    y: Sequence[int] | np.ndarray,
    *,
    lambdas_tau: Sequence[float] = DEFAULT_LAMBDAS_TAU,
    pooling: str = "last",
    attention_query: np.ndarray | None = None,
) -> DiscriminantFamily:
    """Fit the closed-form regularized discriminant family ``w_lambda`` (arXiv:2611.19499)."""
    X = pool_sequence_activations(np.asarray(H, dtype=np.float64), mode=pooling, attention_query=attention_query)
    labels = np.asarray(y, dtype=np.int64).reshape(-1)
    if X.shape[0] != labels.size:
        raise ValueError(f"H has {X.shape[0]} rows, y has {labels.size}")

    mask1 = labels == 1
    mask0 = labels == 0
    if not mask1.any() or not mask0.any():
        raise ValueError("y must contain both positive (1) and negative (0) examples")

    x0 = X[mask0]
    x1 = X[mask1]
    mu_0 = x0.mean(axis=0)
    mu_1 = x1.mean(axis=0)
    delta_mu = mu_1 - mu_0

    pi = float(mask1.mean())
    d = int(X.shape[1])
    c0 = x0 - mu_0
    c1 = x1 - mu_1
    s0 = (c0.T @ c0) / max(len(x0), 1)
    s1 = (c1.T @ c1) / max(len(x1), 1)
    sigma_w = (1.0 - pi) * s0 + pi * s1
    tau = max(float(np.trace(sigma_w)) / max(d, 1), 1e-8)

    # Eigendecompose symmetric PSD Sigma_W once so sweeping any number of lambdas is O(d^2).
    eigvals, eigvecs = np.linalg.eigh(sigma_w)
    eigvals = np.clip(eigvals, 0.0, None)
    proj = eigvecs.T @ delta_mu

    lam_list = sorted(float(x) for x in lambdas_tau)
    directions: dict[float, np.ndarray] = {}
    for lam_t in lam_list:
        lam = max(lam_t, 1e-9) * tau
        w = eigvecs @ (proj / (eigvals + lam))
        directions[lam_t] = _unit(w)

    return DiscriminantFamily(
        lambdas_tau=lam_list,
        directions=directions,
        delta_mu=delta_mu,
        mu_0=mu_0,
        mu_1=mu_1,
        tau=tau,
        pooling=pooling,
    )


def select_read_write_directions(
    family: DiscriminantFamily,
    H_val: np.ndarray,
    y_val: Sequence[int] | np.ndarray,
    *,
    steer_scorer: Callable[[np.ndarray], float] | None = None,
) -> ReadWriteSelection:
    """Select optimal read (detection) and write (steering) directions along the family.

    If ``steer_scorer`` is provided, it maps a candidate unit direction ``w`` to a
    causal steering score (at fixed side-effect budget). Otherwise, defaults to the
    mean-difference end of the family (consistent with arXiv:2611.19499's 59/60 result)
    and notes that causal steering was not scored.
    """
    X = pool_sequence_activations(np.asarray(H_val, dtype=np.float64), mode=family.pooling)
    yv = np.asarray(y_val, dtype=np.int64).reshape(-1)
    if len(set(yv.tolist())) < 2:
        raise ValueError("y_val must contain both positive (1) and negative (0) examples")

    read_auroc: dict[float, float] = {}
    for lam_t in family.lambdas_tau:
        scores = X @ family.directions[lam_t]
        read_auroc[lam_t] = float(roc_auc_score(yv, scores))

    read_lam = max(family.lambdas_tau, key=lambda lt: (read_auroc[lt], -lt))
    read_dir = family.directions[read_lam]

    notes: list[str] = []
    write_scores: dict[float, float] = {}
    if steer_scorer is not None:
        for lam_t in family.lambdas_tau:
            write_scores[lam_t] = float(steer_scorer(family.directions[lam_t]))
        write_lam = max(family.lambdas_tau, key=lambda lt: (write_scores[lt], lt))
    else:
        write_lam = max(family.lambdas_tau)
        for lam_t in family.lambdas_tau:
            write_scores[lam_t] = float(np.dot(family.directions[lam_t], family.mean_diff_direction))
        notes.append(
            "No causal steer_scorer supplied; write_direction defaults to the mean-difference "
            "end (arXiv:2611.19499 prior). Run causal evaluation before claiming steerability."
        )

    write_dir = family.directions[write_lam]
    cos_rw = float(np.dot(read_dir, write_dir))
    dissociated = bool(read_lam != write_lam and cos_rw < 0.98)
    notes.append(f"read_lambda_tau={read_lam} write_lambda_tau={write_lam} cos={cos_rw:.4f}")

    return ReadWriteSelection(
        read_lambda_tau=read_lam,
        write_lambda_tau=write_lam,
        read_direction=read_dir,
        write_direction=write_dir,
        read_auroc_by_lambda=read_auroc,
        write_score_by_lambda=write_scores,
        read_write_cosine=cos_rw,
        dissociated=dissociated,
        notes=notes,
    )


def fit_linear_transfer_map(
    H_src: np.ndarray,
    H_dst: np.ndarray,
    *,
    ridge: float = 1e-2,
) -> np.ndarray:
    """Fit ridge linear map ``M`` such that ``(H_src - mu_s) @ M.T ≈ (H_dst - mu_d)``.

    Returns ``M`` of shape ``(d_dst, d_src)`` so a displacement ``delta`` in src maps to
    ``M @ delta`` in dst. Fitted on neutral/benign paired text only (no concept labels).
    """
    Xs = np.asarray(H_src, dtype=np.float64)
    Xd = np.asarray(H_dst, dtype=np.float64)
    if Xs.shape[0] != Xd.shape[0]:
        raise ValueError(f"Mismatched sample counts: {Xs.shape[0]} vs {Xd.shape[0]}")
    Xs_c = Xs - Xs.mean(axis=0, keepdims=True)
    Xd_c = Xd - Xd.mean(axis=0, keepdims=True)
    n, ds = Xs_c.shape
    reg = max(float(ridge), 1e-6)
    if n < ds:
        gram = Xs_c @ Xs_c.T + reg * np.eye(n)
        m_t = Xs_c.T @ np.linalg.solve(gram, Xd_c)
    else:
        gram = Xs_c.T @ Xs_c + reg * np.eye(ds)
        m_t = np.linalg.solve(gram, Xs_c.T @ Xd_c)
    return m_t.T  # (d_dst, d_src)


def transfer_steer_direction(delta_a: np.ndarray, M_a_to_b: np.ndarray) -> np.ndarray:
    """Steering law (forward displacement): ``delta_{A->B} = unit(M_{A->B} @ delta_A)``."""
    return _unit(np.asarray(M_a_to_b, dtype=np.float64) @ np.asarray(delta_a, dtype=np.float64).reshape(-1))


def transfer_probe_direction(w_a: np.ndarray, M_b_to_a: np.ndarray) -> np.ndarray:
    """Probe law (pullback functional): ``w_{A->B} = unit(M_{B->A}^T @ w_A)``."""
    return _unit(np.asarray(M_b_to_a, dtype=np.float64).T @ np.asarray(w_a, dtype=np.float64).reshape(-1))


def transfer_retention_ratio(
    transferred_score: float,
    target_score: float,
    *,
    chance: float = 0.5,
) -> tuple[float, str]:
    """Compute ``rho = (transferred - chance) / (target - chance)`` and sharing tier."""
    denom = float(target_score) - float(chance)
    if abs(denom) < 1e-9:
        return 0.0, "inconclusive"
    rho = (float(transferred_score) - float(chance)) / denom
    if rho >= 0.8:
        tier = "strong"
    elif rho >= 0.5:
        tier = "moderate"
    else:
        tier = "weak"
    return float(rho), tier


def attention_guided_features(
    H_seq: np.ndarray,
    attention_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Attention-weighted token features. ``H_seq`` is ``(n, t, d)``."""
    arr = np.asarray(H_seq, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("H_seq must be (n_samples, seq, hidden)")
    if attention_weights is None:
        return pool_sequence_activations(arr, mode="mean")
    w = np.asarray(attention_weights, dtype=np.float64)
    if w.ndim == 1:
        w = np.broadcast_to(w, arr.shape[:2])
    if w.shape != arr.shape[:2]:
        raise ValueError(f"attention_weights shape {w.shape} != {arr.shape[:2]}")
    w = np.clip(w, 0.0, None)
    w = w / np.clip(w.sum(axis=1, keepdims=True), 1e-12, None)
    return np.einsum("bt,btd->bd", w, arr)


def select_intervention_layer(
    layer_scores: dict[int, float] | list[float],
) -> int:
    """Pick the layer with the strongest causal or probe score."""
    if isinstance(layer_scores, dict):
        return int(max(layer_scores, key=layer_scores.get))
    scores = list(layer_scores)
    if not scores:
        raise ValueError("layer_scores is empty")
    return int(max(range(len(scores)), key=lambda i: scores[i]))


def context_adaptive_direction(
    directions_by_context: dict[str, np.ndarray],
    context: str,
    *,
    fallback: str | None = None,
) -> np.ndarray:
    """Select a steering/probe direction for the current context."""
    if context in directions_by_context:
        return _unit(directions_by_context[context])
    if fallback and fallback in directions_by_context:
        return _unit(directions_by_context[fallback])
    if not directions_by_context:
        raise ValueError("no context directions")
    # Mean direction as a conservative fallback
    stacked = np.stack([_unit(v) for v in directions_by_context.values()])
    return _unit(stacked.mean(axis=0))


def nonlinear_steer(
    h: np.ndarray,
    direction: np.ndarray,
    *,
    coeff: float = 1.0,
    quadratic: float = 0.0,
) -> np.ndarray:
    """Linear steer plus optional quadratic context term along the same axis."""
    hv = np.asarray(h, dtype=np.float64).reshape(-1)
    w = _unit(direction)
    proj = float(np.dot(hv, w))
    return hv + float(coeff) * w + float(quadratic) * proj * w


def optimize_intervention(
    direction: np.ndarray,
    *,
    target_gain: float,
    kl: float,
    lam: float = 0.5,
    gamma: float = 0.1,
    strengths: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0),
) -> dict[str, float]:
    """Grid-search strength for ``R - λ KL - γ ||δ||²``."""
    w = _unit(direction)
    best = {"strength": 0.0, "objective": -1e18, "norm": 0.0}
    for s in strengths:
        delta = float(s) * w
        obj = float(target_gain) * float(s) - float(lam) * float(kl) * float(s) - float(gamma) * float(np.dot(delta, delta))
        if obj > best["objective"]:
            best = {"strength": float(s), "objective": float(obj), "norm": float(np.linalg.norm(delta))}
    return best


def probe_gated_steer_vector(
    h: np.ndarray,
    read_dir: np.ndarray,
    write_dir: np.ndarray,
    *,
    threshold: float,
    coeff: float,
    scale_by_norm: bool = False,
) -> tuple[np.ndarray, bool, float]:
    """Probe with ``read_dir``; apply ``write_dir`` only if score >= threshold (H2c)."""
    hv = np.asarray(h, dtype=np.float64).reshape(-1)
    r = _unit(read_dir)
    w = _unit(write_dir)
    score = float(np.dot(hv, r))
    if score < float(threshold):
        return hv.copy(), False, score
    step = float(coeff) * (float(np.linalg.norm(hv)) if scale_by_norm else 1.0)
    return hv + step * w, True, score


__all__ = [
    "DEFAULT_LAMBDAS_TAU",
    "DiscriminantFamily",
    "ReadWriteSelection",
    "attention_guided_features",
    "context_adaptive_direction",
    "fit_discriminant_family",
    "fit_linear_transfer_map",
    "nonlinear_steer",
    "optimize_intervention",
    "pool_sequence_activations",
    "probe_gated_steer_vector",
    "select_intervention_layer",
    "select_read_write_directions",
    "transfer_probe_direction",
    "transfer_retention_ratio",
    "transfer_steer_direction",
]

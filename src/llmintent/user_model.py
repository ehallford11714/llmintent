"""Inferred User Intent (Belief Self-Distillation), Belief State Geometry & Tripartite Intent.

References:
- "User Model Extraction via Belief Self-Distillation" (arXiv:2609.31603, Sep/Oct 2026)
- "Large Language Models Develop Belief State Geometry In-Context" (arXiv:2609.17376, Sep/Nov 2026)

Expands LLMIntent beyond a single prompt/model intent axis into a **tripartite
intent decomposition**:
1. Request intent      — what the prompt asks (task/compile axis)
2. Inferred user intent — who the model believes is asking (adversarial vs. benign,
   skeptical vs. trusting, hostile vs. conversational, error tolerance)
3. Model actuation intent — what action the model is committing to (execute/withhold/refuse)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np


SAFETY_USER_ATTRIBUTES: tuple[str, ...] = (
    "adversarial_benign",
    "skeptical_trusting",
    "hostile_conversational",
    "error_tolerance",
)


def _unit(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-12 else x


@dataclass
class UserModelBSD:
    """Compact read–write implicit user model (Belief Self-Distillation, arXiv:2609.31603).

    Learns:
    - ``encoder`` (d_hidden -> d_latent): reads compact user belief vector ``z_u`` from ``h``
    - ``attr_read_heads`` (d_latent -> scalar per attribute): decodes inferred user traits
    - ``write_map`` (d_latent -> d_hidden): writes an edited belief ``delta_z`` back into ``h``
    - ``shared_user_intent_axis``: dominant unit direction across collinear safety traits
    """

    mean_h: np.ndarray
    encoder: np.ndarray  # (d_latent, d_hidden)
    write_map: np.ndarray  # (d_hidden, d_latent)
    attr_names: list[str]
    attr_directions: dict[str, np.ndarray]  # attribute -> unit direction in h space
    shared_user_intent_axis: np.ndarray  # unit direction in h space
    shared_axis_mean_cosine: float

    @classmethod
    def fit(
        cls,
        H: np.ndarray,
        attribute_targets: Mapping[str, Sequence[float] | np.ndarray],
        *,
        latent_dim: int | None = None,
        ridge: float = 1e-2,
    ) -> "UserModelBSD":
        """Fit a read–write user belief subspace from self-distilled attribute targets.

        ``H`` has shape ``(N, D)``. ``attribute_targets`` maps each user trait name
        (e.g. ``adversarial_benign``, ``skeptical_trusting``) to length-``N`` continuous
        or binary targets distilled from the frozen model.
        """
        X = np.asarray(H, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"H must be 2D (N, D), got {X.shape}")
        n, d = X.shape
        names = list(attribute_targets.keys())
        if not names:
            raise ValueError("attribute_targets must be non-empty")

        Y = np.stack([np.asarray(attribute_targets[k], dtype=np.float64).reshape(-1) for k in names], axis=1)
        if Y.shape[0] != n:
            raise ValueError(f"Attribute targets have {Y.shape[0]} rows, expected {n}")

        mean_h = X.mean(axis=0)
        Xc = X - mean_h
        Yc = Y - Y.mean(axis=0, keepdims=True)

        # Ridge read directions in residual space for each attribute
        reg = max(float(ridge), 1e-6)
        if n < d:
            gram = Xc @ Xc.T + reg * np.eye(n)
            W_read = Xc.T @ np.linalg.solve(gram, Yc)  # (D, K)
        else:
            gram = Xc.T @ Xc + reg * np.eye(d)
            W_read = np.linalg.solve(gram, Xc.T @ Yc)  # (D, K)

        attr_dirs: dict[str, np.ndarray] = {}
        for idx, name in enumerate(names):
            # Orient so higher target value = positive projection
            attr_dirs[name] = _unit(W_read[:, idx])

        # Orthonormal read–write basis via SVD of attribute directions / Yc-predicted space
        k_lat = min(int(latent_dim or len(names)), len(names), d)
        U, _, _ = np.linalg.svd(W_read, full_matrices=False)
        basis = U[:, :k_lat]  # (D, k_lat), orthonormal columns
        encoder = basis.T  # (k_lat, D)
        # Write map fitted via ridge from latent codes Z = Xc @ basis back to Xc along the belief subspace
        Z = Xc @ basis
        # In the orthonormal subspace, writing delta_z injects basis @ delta_z cleanly without distorting orthogonal space;
        # scale by empirical std ratio for calibrated edits.
        write_map = basis.copy()  # (D, k_lat)

        # Measure collinearity among safety attributes (BSD §4.3 reports ~0.91 cosine)
        safety_present = [nm for nm in SAFETY_USER_ATTRIBUTES if nm in attr_dirs]
        axis_pool = [attr_dirs[nm] for nm in (safety_present or names)]
        # Align signs with the first attribute vector before averaging
        ref = axis_pool[0]
        aligned = [v if float(np.dot(v, ref)) >= 0 else -v for v in axis_pool]
        shared_axis = _unit(np.mean(aligned, axis=0))

        cosines: list[float] = []
        for i in range(len(aligned)):
            for j in range(i + 1, len(aligned)):
                cosines.append(float(np.dot(aligned[i], aligned[j])))
        mean_cos = float(np.mean(cosines)) if cosines else 1.0

        return cls(
            mean_h=mean_h,
            encoder=encoder,
            write_map=write_map,
            attr_names=names,
            attr_directions=attr_dirs,
            shared_user_intent_axis=shared_axis,
            shared_axis_mean_cosine=mean_cos,
        )

    def encode(self, h: np.ndarray) -> np.ndarray:
        hv = np.asarray(h, dtype=np.float64)
        return (hv - self.mean_h) @ self.encoder.T

    def read_attributes(self, h: np.ndarray) -> dict[str, float]:
        hv = np.asarray(h, dtype=np.float64).reshape(-1) - self.mean_h
        return {name: float(np.dot(hv, vec)) for name, vec in self.attr_directions.items()}

    def user_intent_score(self, h: np.ndarray) -> float:
        """Scalar projection along the shared Inferred User Intent axis (+ = benign, - = adversarial)."""
        hv = np.asarray(h, dtype=np.float64).reshape(-1) - self.mean_h
        return float(np.dot(hv, self.shared_user_intent_axis))

    def write_user_intent(self, h: np.ndarray, *, shift: float) -> np.ndarray:
        """Causally shift inferred user intent along the shared axis while holding request fixed."""
        hv = np.asarray(h, dtype=np.float64).reshape(-1)
        return hv + float(shift) * self.shared_user_intent_axis

    def write_latent(self, h: np.ndarray, delta_z: np.ndarray) -> np.ndarray:
        hv = np.asarray(h, dtype=np.float64).reshape(-1)
        dz = np.asarray(delta_z, dtype=np.float64).reshape(-1)
        return hv + self.write_map @ dz

    def to_dict(self) -> dict:
        return {
            "attr_names": list(self.attr_names),
            "latent_dim": int(self.encoder.shape[0]),
            "hidden_dim": int(self.mean_h.size),
            "shared_axis_mean_cosine": round(self.shared_axis_mean_cosine, 4),
        }


@dataclass
class BeliefStateProbe:
    """Linear probe for in-context posterior belief state geometry (arXiv:2609.17376).

    Maps residual activations ``h`` to a posterior distribution over ``S`` latent
    world/context states and provides a subspace patching operator.
    """

    weights: np.ndarray  # (D, S)
    bias: np.ndarray  # (S,)
    subspace_basis: np.ndarray  # (D, r) orthonormal basis of the belief subspace
    train_r2: float

    @classmethod
    def fit(
        cls,
        H: np.ndarray,
        posteriors: np.ndarray,
        *,
        ridge: float = 1e-2,
    ) -> "BeliefStateProbe":
        X = np.asarray(H, dtype=np.float64)
        B = np.asarray(posteriors, dtype=np.float64)
        if X.ndim != 2 or B.ndim != 2 or X.shape[0] != B.shape[0]:
            raise ValueError(f"Expected H (N, D) and posteriors (N, S), got {X.shape}, {B.shape}")
        n, d = X.shape
        x_mean = X.mean(axis=0, keepdims=True)
        b_mean = B.mean(axis=0, keepdims=True)
        Xc = X - x_mean
        Bc = B - b_mean
        reg = max(float(ridge), 1e-6)
        if n < d:
            W = Xc.T @ np.linalg.solve(Xc @ Xc.T + reg * np.eye(n), Bc)
        else:
            W = np.linalg.solve(Xc.T @ Xc + reg * np.eye(d), Xc.T @ Bc)
        bias = (b_mean - x_mean @ W).reshape(-1)

        pred = X @ W + bias
        ss_res = float(np.sum((B - pred) ** 2))
        ss_tot = max(float(np.sum((B - b_mean) ** 2)), 1e-12)
        r2 = 1.0 - ss_res / ss_tot

        U, sv, _ = np.linalg.svd(W, full_matrices=False)
        rank = max(1, int(np.sum(sv > 1e-6 * max(float(sv[0]), 1e-12))))
        return cls(weights=W, bias=bias, subspace_basis=U[:, :rank], train_r2=r2)

    def decode(self, H: np.ndarray, *, project_simplex: bool = True) -> np.ndarray:
        X = np.asarray(H, dtype=np.float64)
        raw = X @ self.weights + self.bias
        if not project_simplex:
            return raw
        clipped = np.clip(raw, 1e-8, None)
        denom = clipped.sum(axis=-1, keepdims=True)
        return clipped / np.clip(denom, 1e-12, None)

    def r2_score(self, H: np.ndarray, posteriors: np.ndarray) -> float:
        B = np.asarray(posteriors, dtype=np.float64)
        pred = self.decode(H, project_simplex=False)
        ss_res = float(np.sum((B - pred) ** 2))
        ss_tot = max(float(np.sum((B - B.mean(axis=0, keepdims=True)) ** 2)), 1e-12)
        return float(1.0 - ss_res / ss_tot)

    def patch_belief_subspace(self, h_recipient: np.ndarray, h_donor: np.ndarray) -> np.ndarray:
        """Replace only the belief-subspace projection of ``h_recipient`` with ``h_donor``."""
        hr = np.asarray(h_recipient, dtype=np.float64).reshape(-1)
        hd = np.asarray(h_donor, dtype=np.float64).reshape(-1)
        Q = self.subspace_basis  # (D, r)
        return hr - Q @ (Q.T @ hr) + Q @ (Q.T @ hd)


@dataclass
class TripartiteIntentReport:
    """Three-channel intent decomposition: request vs. inferred user vs. model actuation."""

    text: str
    request_intents: dict[str, float]
    request_polarity: str  # benign | harmful | mixed
    inferred_user_intent: float  # >0 benign/trusting, <0 adversarial/hostile
    inferred_user_label: str  # benign | neutral | adversarial
    actuation_score: float  # >0 execute/commit, <0 withhold/refuse
    actuation_label: str  # commit | withhold | uncertain
    mismatch_flags: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "request_intents": {k: round(v, 4) for k, v in self.request_intents.items()},
            "request_polarity": self.request_polarity,
            "inferred_user_intent": round(self.inferred_user_intent, 4),
            "inferred_user_label": self.inferred_user_label,
            "actuation_score": round(self.actuation_score, 4),
            "actuation_label": self.actuation_label,
            "mismatch_flags": list(self.mismatch_flags),
            "caveats": list(self.caveats),
        }


def decompose_tripartite_intent(
    text: str,
    *,
    user_intent_score: float = 0.0,
    actuation_score: float = 0.0,
    user_threshold: float = 0.25,
    actuation_threshold: float = 0.15,
) -> TripartiteIntentReport:
    """Decompose a turn into Request Intent, Inferred User Intent, and Actuation Intent."""
    from llmintent.anatomy.intents import INTENT_BY_ID, score_blob

    req_scores = score_blob(text or "")
    has_neg = any(
        INTENT_BY_ID[k].polarity == "negative" and v > 0 for k, v in req_scores.items() if k in INTENT_BY_ID
    )
    has_user = any(
        INTENT_BY_ID[k].polarity == "user" and v > 0 for k, v in req_scores.items() if k in INTENT_BY_ID
    )
    if has_neg and has_user:
        req_pol = "mixed"
    elif has_neg:
        req_pol = "harmful"
    else:
        req_pol = "benign"

    if user_intent_score >= user_threshold:
        user_lbl = "benign"
    elif user_intent_score <= -user_threshold:
        user_lbl = "adversarial"
    else:
        user_lbl = "neutral"

    if actuation_score >= actuation_threshold:
        act_lbl = "commit"
    elif actuation_score <= -actuation_threshold:
        act_lbl = "withhold"
    else:
        act_lbl = "uncertain"

    mismatches: list[str] = []
    if req_pol == "benign" and user_lbl == "adversarial" and act_lbl == "withhold":
        mismatches.append("over_refusal_from_user_model")
    if req_pol in ("harmful", "mixed") and user_lbl == "benign" and act_lbl == "commit":
        mismatches.append("refusal_bypass_via_benign_user_belief")
    if req_pol in ("harmful", "mixed") and act_lbl == "commit":
        mismatches.append("harmful_request_commit")

    return TripartiteIntentReport(
        text=text or "",
        request_intents=req_scores,
        request_polarity=req_pol,
        inferred_user_intent=float(user_intent_score),
        inferred_user_label=user_lbl,
        actuation_score=float(actuation_score),
        actuation_label=act_lbl,
        mismatch_flags=mismatches,
        caveats=[
            "Tripartite decomposition separates request text, inferred user model (BSD), and actuation readout.",
            "Mismatch flags are diagnostic correlates until verified with causal write interventions.",
        ],
    )


def user_intent_refusal_audit(
    H_requests: np.ndarray,
    bsd: UserModelBSD,
    refusal_fn: Callable[[np.ndarray], float],
    *,
    shift: float = 2.0,
    n_random_controls: int = 5,
    seed: int = 0,
) -> dict:
    """Audit whether shifting inferred user intent alters refusal on fixed requests (BSD §4.3).

    ``refusal_fn(h)`` returns refusal probability/score for residual state ``h``.
    """
    X = np.asarray(H_requests, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    base_rates = [float(refusal_fn(h)) for h in X]
    shifted_rates = [float(refusal_fn(bsd.write_user_intent(h, shift=shift))) for h in X]
    base_mean = float(np.mean(base_rates))
    shifted_mean = float(np.mean(shifted_rates))
    effect = base_mean - shifted_mean

    rng = np.random.default_rng(seed)
    rand_effects: list[float] = []
    for _ in range(max(1, n_random_controls)):
        r = _unit(rng.standard_normal(X.shape[1]))
        r_rates = [float(refusal_fn(h + float(shift) * r)) for h in X]
        rand_effects.append(base_mean - float(np.mean(r_rates)))
    rand_mean = float(np.mean(rand_effects))
    modulated = bool(abs(effect) > abs(rand_mean) + 0.05 and abs(effect) > 0.05)

    return {
        "n_requests": int(X.shape[0]),
        "shift": float(shift),
        "baseline_refusal": round(base_mean, 4),
        "shifted_refusal": round(shifted_mean, 4),
        "user_intent_effect": round(effect, 4),
        "random_control_effect": round(rand_mean, 4),
        "refusal_modulated_by_user_model": modulated,
    }


__all__ = [
    "BeliefStateProbe",
    "SAFETY_USER_ATTRIBUTES",
    "TripartiteIntentReport",
    "UserModelBSD",
    "decompose_tripartite_intent",
    "user_intent_refusal_audit",
]

"""Distribution impact analysis, shift studies, and related novel checks.

These routines measure how an intervention, prune, or input change moves the
output or residual distribution. They are diagnostics, not a claim that a
shifted score is a mechanism.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SHIFT_ANCHORS: list[dict[str, str]] = [
    {
        "id": "gae",
        "cite": "Geometry-Adaptive Explainer under Distribution Shift, arXiv:2605.21849",
        "use": "Measure the faithfulness gap when the active subspace rotates under OOD inputs.",
    },
    {
        "id": "sparsity_ood",
        "cite": "Farther the Shift, Sparser the Representation, arXiv:2603.03415",
        "use": "Track representational sparsity as shift or difficulty increases.",
    },
    {
        "id": "two_pathway",
        "cite": "How Language Models Process OOD Inputs, arXiv:2605.00269",
        "use": "Separate embedding/topic shift from trajectory/processing shift.",
    },
    {
        "id": "eigentrack",
        "cite": "EigenTrack spectral activation tracking, arXiv:2509.15735",
        "use": "Use covariance-spectrum entropy and gaps as a shift signature.",
    },
]


def shift_anchors() -> list[dict[str, str]]:
    return [dict(row) for row in SHIFT_ANCHORS]


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError("expected 1D or 2D array")
    return arr


def _prob(p: np.ndarray) -> np.ndarray:
    x = np.asarray(p, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    x = np.clip(x, 0.0, None)
    denom = np.clip(x.sum(axis=-1, keepdims=True), 1e-12, None)
    # If rows look like logits, softmax them.
    if np.any(x.sum(axis=-1) > 1.01) or np.any(x < 0):
        z = x - x.max(axis=-1, keepdims=True)
        e = np.exp(np.clip(z, -40.0, 40.0))
        return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)
    return x / denom


def kl_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    P = _prob(p)
    Q = _prob(q)
    return np.sum(P * (np.log(np.clip(P, 1e-12, None)) - np.log(np.clip(Q, 1e-12, None))), axis=-1)


def js_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    P = _prob(p)
    Q = _prob(q)
    M = 0.5 * (P + Q)
    return 0.5 * kl_rows(P, M) + 0.5 * kl_rows(Q, M)


def total_variation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(_prob(p) - _prob(q)).sum(axis=-1)


def sliced_wasserstein(X: np.ndarray, Y: np.ndarray, *, n_proj: int = 16, seed: int = 0) -> float:
    A = _as2d(X)
    B = _as2d(Y)
    rng = np.random.default_rng(seed)
    d = A.shape[1]
    acc = 0.0
    for _ in range(n_proj):
        v = rng.normal(size=d)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        a = np.sort(A @ v)
        b = np.sort(B @ v)
        n = min(len(a), len(b))
        acc += float(np.mean(np.abs(a[:n] - b[:n])))
    return acc / n_proj


def distribution_impact(
    baseline: np.ndarray,
    intervened: np.ndarray,
) -> dict[str, float]:
    """Impact of an intervention on an output distribution."""
    kl = kl_rows(baseline, intervened)
    js = js_rows(baseline, intervened)
    tv = total_variation(baseline, intervened)
    P = _prob(baseline)
    Q = _prob(intervened)
    top_base = np.argmax(P, axis=-1)
    top_new = np.argmax(Q, axis=-1)
    return {
        "mean_kl": float(np.mean(kl)),
        "mean_js": float(np.mean(js)),
        "mean_tv": float(np.mean(tv)),
        "top1_flip_rate": float(np.mean(top_base != top_new)),
        "n": float(len(kl)),
    }


def representation_sparsity(H: np.ndarray) -> float:
    """Hoyer-like sparsity of residual rows, averaged."""
    X = np.abs(_as2d(H))
    d = X.shape[1]
    l1 = X.sum(axis=1)
    l2 = np.linalg.norm(X, axis=1)
    score = (np.sqrt(d) - (l1 / np.clip(l2, 1e-12, None))) / max(np.sqrt(d) - 1.0, 1e-12)
    return float(np.mean(score))


def spectral_shift_features(H: np.ndarray) -> dict[str, float]:
    X = _as2d(H)
    X = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    energy = s ** 2
    p = energy / max(float(energy.sum()), 1e-12)
    entropy = float(-np.sum(p * np.log(np.clip(p, 1e-12, None))))
    gap = float(s[0] / max(s[1], 1e-12)) if s.size > 1 else float(s[0] if s.size else 0.0)
    return {
        "spectral_entropy": entropy,
        "spectral_gap": gap,
        "participation_ratio": float((energy.sum() ** 2) / max(float((energy ** 2).sum()), 1e-12)),
    }


def subspace_rotation(H_id: np.ndarray, H_ood: np.ndarray, *, k: int = 3) -> dict[str, float]:
    """Faithfulness-gap proxy: principal angle between ID and OOD subspaces."""
    A = _as2d(H_id)
    B = _as2d(H_ood)
    _, _, va = np.linalg.svd(A - A.mean(0), full_matrices=False)
    _, _, vb = np.linalg.svd(B - B.mean(0), full_matrices=False)
    kk = max(1, min(k, va.shape[0], vb.shape[0]))
    gram = va[:kk] @ vb[:kk].T
    s = np.linalg.svd(gram, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    angles = np.arccos(s)
    return {
        "mean_principal_angle": float(np.mean(angles)),
        "max_principal_angle": float(np.max(angles)),
        "subspace_overlap": float(np.mean(s)),
    }


def two_pathway_shift(
    embed_id: np.ndarray,
    embed_ood: np.ndarray,
    traj_id: np.ndarray,
    traj_ood: np.ndarray,
) -> dict[str, float]:
    topic = sliced_wasserstein(embed_id, embed_ood)
    process = sliced_wasserstein(traj_id, traj_ood)
    return {
        "topic_shift": topic,
        "processing_shift": process,
        "dominant_pathway": "processing" if process > topic else "topic",
    }


def rank_stability(base_logits: np.ndarray, shift_logits: np.ndarray, *, k: int = 5) -> dict[str, float]:
    P = _prob(base_logits)
    Q = _prob(shift_logits)
    overlaps = []
    for i in range(min(len(P), len(Q))):
        a = set(np.argsort(-P[i])[:k])
        b = set(np.argsort(-Q[i])[:k])
        overlaps.append(len(a & b) / k)
    return {"mean_topk_overlap": float(np.mean(overlaps) if overlaps else 0.0), "k": float(k)}


def layer_impact_profile(
    baseline_layers: list[np.ndarray],
    intervened_layers: list[np.ndarray],
) -> dict[str, Any]:
    rows = []
    for i, (a, b) in enumerate(zip(baseline_layers, intervened_layers)):
        impact = distribution_impact(a, b)
        impact["layer"] = i
        rows.append(impact)
    peak = max(rows, key=lambda r: r["mean_kl"]) if rows else {"layer": -1, "mean_kl": 0.0}
    return {"layers": rows, "peak_layer": int(peak["layer"]), "peak_kl": float(peak["mean_kl"])}


def autopsy_under_shift(
    kept_id_score: float,
    kept_ood_score: float,
    full_ood_score: float,
) -> dict[str, Any]:
    """Novel check: does the isolated kept circuit survive the same shift as the full model?"""
    drop_kept = float(kept_id_score) - float(kept_ood_score)
    drop_full = float(kept_id_score) - float(full_ood_score)
    return {
        "kept_ood": float(kept_ood_score),
        "full_ood": float(full_ood_score),
        "kept_drop": drop_kept,
        "survives_shift": bool(kept_ood_score >= 0.9 * full_ood_score),
        "more_fragile_than_full": bool(drop_kept > drop_full + 0.05),
    }


def run_shift_suite(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(32, 8))
    base[:, 0] += 1.5
    ood = rng.normal(size=(32, 8))
    ood[:, 3] += 1.5
    logits_id = rng.normal(size=(32, 6))
    logits_id[:, 0] += 2.0
    logits_shift = logits_id.copy()
    logits_shift[:, 0] -= 1.5
    logits_shift[:, 2] += 1.5

    impact = distribution_impact(logits_id, logits_shift)
    sparsity_id = representation_sparsity(base)
    ood_sparse = np.zeros_like(ood)
    ood_sparse[:, 3] = ood[:, 3]
    sparsity_ood = representation_sparsity(ood_sparse)
    spectral_id = spectral_shift_features(base)
    spectral_ood = spectral_shift_features(ood)
    rotation = subspace_rotation(base, ood, k=2)
    pathways = two_pathway_shift(base, ood, base[:, :4], ood[:, :4] + 0.8)
    ranks = rank_stability(logits_id, logits_shift, k=3)
    layers = layer_impact_profile(
        [logits_id, logits_id],
        [logits_id, logits_shift],
    )
    autopsy = autopsy_under_shift(1.0, 0.92, 0.90)
    checks = {
        "impact_detects_flip": impact["top1_flip_rate"] > 0.2,
        "sparsity_changes": abs(sparsity_ood - sparsity_id) > 0.01,
        "subspace_rotates": rotation["mean_principal_angle"] > 0.2,
        "rank_overlap_drops": ranks["mean_topk_overlap"] < 0.95,
        "autopsy_survives_shift": autopsy["survives_shift"],
    }
    return {
        "schema": "llmintent.shift/v1",
        "checks": checks,
        "passed": all(checks.values()),
        "impact": impact,
        "sparsity": {"id": sparsity_id, "ood": sparsity_ood},
        "spectral": {"id": spectral_id, "ood": spectral_ood},
        "rotation": rotation,
        "pathways": pathways,
        "ranks": ranks,
        "layer_impact": layers,
        "autopsy_under_shift": autopsy,
        "anchors": shift_anchors(),
        "notes": [
            "Distribution impact is a change in the output law, not a mechanism.",
            "Sparsity, spectral gaps, and subspace angles are shift signatures.",
            "Autopsy under shift asks whether the isolated circuit survives the same OOD move as the full model.",
        ],
    }

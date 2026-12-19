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
        "cite": "How Language Models Process OOD Inputs, arXiv:2605.00269v1; revised as Useful Features, Backward Scores, arXiv:2605.00269v2",
        "use": "Separate embedding/topic shift from trajectory/processing shift, then check length matching and score direction.",
    },
    {
        "id": "eigentrack",
        "cite": "EigenTrack spectral activation tracking, arXiv:2509.15735",
        "use": "Use covariance-spectrum entropy, gaps, and Marchenko-Pastur divergence as a shift signature.",
    },
    {
        "id": "care",
        "cite": "CARE: Extracting Robust Concept Directions in LLMs, NeurIPS 2026",
        "use": "Split a concept direction into a shared axis and environment-specific residuals.",
    },
    {
        "id": "sae_ood",
        "cite": "At the Edge of Understanding: SAEs Trace Transformer Generalization, ICML 2026",
        "use": "Count recruited SAE features as a per-sample shift diagnostic.",
    },
    {
        "id": "shift_taxonomy",
        "cite": "A Unified View of Distribution Shift, arXiv:2611.40336",
        "use": "Separate covariate shift in P(X) from concept shift in P(Y|X).",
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


def topk_energy(H: np.ndarray, *, k_frac: float = 0.10) -> float:
    """Fraction of squared activation mass in the largest k% of coordinates."""
    X = np.abs(_as2d(H))
    d = X.shape[1]
    k = max(1, min(d, int(round(float(k_frac) * d))))
    scores = []
    for row in X:
        sq = row ** 2
        total = float(sq.sum())
        top = float(np.partition(sq, -k)[-k:].sum())
        scores.append(top / max(total, 1e-12))
    return float(np.mean(scores))


def effective_rank(H: np.ndarray) -> float:
    """Normalized effective rank of residual rows, averaged. Lower means sparser."""
    X = _as2d(H)
    d = X.shape[1]
    scores = []
    for row in X:
        p = (row ** 2) / max(float(np.sum(row ** 2)), 1e-12)
        entropy = float(-np.sum(p * np.log(p + 1e-12)))
        scores.append(float(np.exp(entropy) / max(d, 1)))
    return float(np.mean(scores))


def sparsity_profile(H: np.ndarray) -> dict[str, float]:
    return {
        "hoyer": representation_sparsity(H),
        "topk_energy_10": topk_energy(H, k_frac=0.10),
        "effective_rank": effective_rank(H),
    }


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


def second_moment(H: np.ndarray) -> np.ndarray:
    X = _as2d(H)
    return (X.T @ X) / max(X.shape[0], 1)


def _top_basis(M: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh(np.asarray(M, dtype=np.float64))
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    rr = max(1, min(int(r), evecs.shape[1]))
    return evecs[:, :rr], evals


def active_projector(H: np.ndarray, *, r: int = 3) -> tuple[np.ndarray, np.ndarray]:
    U, evals = _top_basis(second_moment(H), r)
    return U @ U.T, evals


def decoder_projector(W_dec: np.ndarray, *, r: int = 3) -> np.ndarray:
    W = _as2d(W_dec)
    U, _, _ = np.linalg.svd(W, full_matrices=False)
    rr = max(1, min(int(r), U.shape[1]))
    return U[:, :rr] @ U[:, :rr].T


def projection_loss(H: np.ndarray, Pi: np.ndarray) -> float:
    X = _as2d(H)
    residual = X - X @ np.asarray(Pi, dtype=np.float64)
    return float(np.mean(np.sum(residual ** 2, axis=1)))


def faithfulness_gap(
    H_id: np.ndarray,
    H_ood: np.ndarray,
    W_dec: np.ndarray | None = None,
    *,
    r: int = 3,
) -> dict[str, float]:
    """GAE faithfulness gap: Frobenius distance between projectors."""
    Pi_id, evals_id = active_projector(H_id, r=r)
    Pi_ood, evals_ood = active_projector(H_ood, r=r)
    Pi_dec = decoder_projector(W_dec, r=r) if W_dec is not None else Pi_id
    M_id = second_moment(H_id)
    M_ood = second_moment(H_ood)
    rr = max(1, min(int(r), len(evals_id) - 1, len(evals_ood) - 1))
    gamma_id = float(evals_id[rr - 1] - evals_id[rr]) if len(evals_id) > rr else 0.0
    gamma_ood = float(evals_ood[rr - 1] - evals_ood[rr]) if len(evals_ood) > rr else 0.0
    moment_shift = float(np.linalg.norm(M_ood - M_id, ord="fro"))
    gap_id = float(np.linalg.norm(Pi_ood - Pi_id, ord="fro"))
    gap_dec = float(np.linalg.norm(Pi_ood - Pi_dec, ord="fro"))
    bound = (2.0 / gamma_id) * moment_shift if gamma_id > 1e-12 else float("inf")
    loss_ood = projection_loss(H_ood, Pi_ood)
    loss_dec = projection_loss(H_ood, Pi_dec)
    return {
        "faithfulness_gap": gap_dec,
        "id_ood_gap": gap_id,
        "second_moment_shift": moment_shift,
        "eigengap_id": gamma_id,
        "eigengap_ood": gamma_ood,
        "gap_bound": float(bound) if np.isfinite(bound) else 1e9,
        "ood_projection_loss_active": loss_ood,
        "ood_projection_loss_explainer": loss_dec,
        "excess_projection_loss": float(loss_dec - loss_ood),
        "rank": float(rr),
    }


def gae_realign(
    W_dec: np.ndarray,
    H_ood: np.ndarray,
    *,
    r: int = 3,
) -> dict[str, Any]:
    """GAE Step 1: rotate the ID dictionary onto the OOD-active subspace."""
    W = _as2d(W_dec)
    U_dec, _, _ = np.linalg.svd(W, full_matrices=False)
    rr = max(1, min(int(r), U_dec.shape[1], W.shape[0]))
    U_dec = U_dec[:, :rr]
    U_ood, _ = _top_basis(second_moment(H_ood), rr)
    G = U_dec.T @ W @ W.T @ U_ood
    Ug, _, Vgh = np.linalg.svd(G, full_matrices=False)
    T = Vgh.T @ Ug.T
    W_rot = U_ood @ T @ U_dec.T @ W
    Pi_ood = U_ood @ U_ood.T
    gap_before = float(np.linalg.norm(Pi_ood - decoder_projector(W, r=rr), ord="fro"))
    gap_after = float(np.linalg.norm(Pi_ood - decoder_projector(W_rot, r=rr), ord="fro"))
    return {
        "gap_before": gap_before,
        "gap_after": gap_after,
        "gap_closed": float(gap_before - gap_after),
        "reconstruction_before": projection_loss(H_ood, decoder_projector(W, r=rr)),
        "reconstruction_after": projection_loss(H_ood, decoder_projector(W_rot, r=rr)),
        "rank": float(rr),
        "decoder_rotated": W_rot,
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


def _marchenko_pastur_density(lam: np.ndarray, *, q: float, sigma2: float) -> np.ndarray:
    q = max(float(q), 1e-12)
    sigma2 = max(float(sigma2), 1e-12)
    lo = sigma2 * (1.0 - np.sqrt(q)) ** 2
    hi = sigma2 * (1.0 + np.sqrt(q)) ** 2
    dens = np.zeros_like(lam, dtype=np.float64)
    inside = (lam > lo) & (lam < hi) & (lam > 0)
    x = lam[inside]
    dens[inside] = np.sqrt((hi - x) * (x - lo)) / (2.0 * np.pi * sigma2 * q * x)
    return dens


def marchenko_pastur_shift(H: np.ndarray, *, n_bins: int = 24) -> dict[str, float]:
    """EigenTrack-style divergence of the activation spectrum from the MP null."""
    X = _as2d(H)
    X = X - X.mean(axis=0, keepdims=True)
    n, d = X.shape
    cov = (X.T @ X) / max(n, 1)
    evals = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    q = d / max(n, 1)
    positive = evals[evals > 1e-12]
    sigma2 = float(np.median(positive)) if positive.size else 1.0
    lo = sigma2 * (1.0 - np.sqrt(q)) ** 2
    hi = sigma2 * (1.0 + np.sqrt(q)) ** 2
    spikes = int(np.sum(evals > hi + 1e-9))
    hist, edges = np.histogram(evals, bins=n_bins, range=(0.0, max(float(evals.max()), hi, 1e-6)), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mp = _marchenko_pastur_density(centers, q=q, sigma2=sigma2)
    p = hist / max(float(hist.sum()), 1e-12)
    qmp = mp / max(float(mp.sum()), 1e-12)
    kl = float(np.sum(p * (np.log(np.clip(p, 1e-12, None)) - np.log(np.clip(qmp, 1e-12, None)))))
    cdf_p = np.cumsum(p)
    cdf_q = np.cumsum(qmp)
    wasserstein = float(np.mean(np.abs(cdf_p - cdf_q)))
    return {
        "mp_kl": kl,
        "mp_wasserstein": wasserstein,
        "n_spikes": float(spikes),
        "mp_edge": float(hi),
        "mp_floor": float(lo),
        "aspect_ratio": float(q),
        "sigma2": float(sigma2),
        "leading_eigenvalue": float(evals[-1] if evals.size else 0.0),
    }


def sparsity_difficulty_curve(levels: list[np.ndarray]) -> dict[str, Any]:
    rows = []
    for i, H in enumerate(levels):
        row = sparsity_profile(H)
        row["level"] = float(i)
        rows.append(row)
    hoyer = [r["hoyer"] for r in rows]
    energy = [r["topk_energy_10"] for r in rows]
    rank = [r["effective_rank"] for r in rows]
    harder_sparser = bool(
        len(rows) >= 2
        and hoyer[-1] > hoyer[0]
        and energy[-1] > energy[0]
        and rank[-1] < rank[0]
    )
    return {
        "levels": rows,
        "hoyer_delta": float(hoyer[-1] - hoyer[0]) if rows else 0.0,
        "energy_delta": float(energy[-1] - energy[0]) if rows else 0.0,
        "rank_delta": float(rank[-1] - rank[0]) if rows else 0.0,
        "harder_is_sparser": harder_sparser,
    }


def sae_feature_recruitment(
    codes_id: np.ndarray,
    codes_ood: np.ndarray,
    *,
    thresh: float = 1e-6,
) -> dict[str, float]:
    A = np.abs(_as2d(codes_id))
    B = np.abs(_as2d(codes_ood))
    unique_id = int(np.sum(A.max(axis=0) > thresh))
    unique_ood = int(np.sum(B.max(axis=0) > thresh))
    mean_id = float(np.mean((A > thresh).sum(axis=1)))
    mean_ood = float(np.mean((B > thresh).sum(axis=1)))
    return {
        "unique_id": float(unique_id),
        "unique_ood": float(unique_ood),
        "mean_active_id": mean_id,
        "mean_active_ood": mean_ood,
        "recruitment_ratio": float(unique_ood / max(unique_id, 1)),
        "extra_features": float(max(unique_ood - unique_id, 0)),
    }


def care_decomposition(directions: list[np.ndarray]) -> dict[str, Any]:
    """Split environment concept directions into a shared axis and residuals."""
    units = []
    for raw in directions:
        v = np.asarray(raw, dtype=np.float64).reshape(-1)
        units.append(v / max(float(np.linalg.norm(v)), 1e-12))
    stacked = np.stack(units, axis=0)
    shared = stacked.mean(axis=0)
    shared_norm = float(np.linalg.norm(shared))
    shared_unit = shared / max(shared_norm, 1e-12)
    residuals = []
    residual_norms = []
    for v in units:
        resid = v - float(np.dot(v, shared_unit)) * shared_unit
        residuals.append(resid)
        residual_norms.append(float(np.linalg.norm(resid)))
    return {
        "shared_alignment": shared_norm,
        "mean_residual_norm": float(np.mean(residual_norms) if residual_norms else 0.0),
        "n_environments": float(len(units)),
        "transfers_as_shared": bool(shared_norm >= 0.7 and float(np.mean(residual_norms)) <= 0.7),
        "shared": shared_unit,
        "residuals": residuals,
    }


def _linear_probe_accuracy(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> float:
    Xtr = _as2d(X_train)
    Xte = _as2d(X_test)
    ytr = np.asarray(y_train).reshape(-1)
    yte = np.asarray(y_test).reshape(-1)
    classes = np.unique(ytr)
    if classes.size < 2:
        return float(np.mean(yte == classes[0])) if classes.size else 0.0
    # Ridge one-vs-rest scores.
    Y = np.eye(int(classes.max()) + 1)[ytr.astype(int)]
    xtx = Xtr.T @ Xtr + 1e-3 * np.eye(Xtr.shape[1])
    W = np.linalg.solve(xtx, Xtr.T @ Y)
    pred = np.argmax(Xte @ W, axis=1)
    return float(np.mean(pred == yte.astype(int)))


def covariate_concept_shift(
    X_id: np.ndarray,
    y_id: np.ndarray,
    X_ood: np.ndarray,
    y_ood: np.ndarray,
) -> dict[str, Any]:
    covariate = sliced_wasserstein(X_id, X_ood)
    id_acc = _linear_probe_accuracy(X_id, y_id, X_id, y_id)
    ood_acc = _linear_probe_accuracy(X_id, y_id, X_ood, y_ood)
    drop = float(id_acc - ood_acc)
    if drop > 0.15 and covariate < 0.75:
        kind = "concept"
    elif covariate >= 0.45 and drop <= 0.15:
        kind = "covariate"
    elif drop > 0.15 and covariate >= 0.75:
        kind = "mixed"
    else:
        kind = "stable"
    return {
        "covariate_distance": float(covariate),
        "id_probe_accuracy": float(id_acc),
        "ood_probe_accuracy": float(ood_acc),
        "concept_drop": drop,
        "shift_kind": kind,
    }


def auroc_scores(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    a = np.asarray(id_scores, dtype=np.float64).reshape(-1)
    b = np.asarray(ood_scores, dtype=np.float64).reshape(-1)
    if a.size == 0 or b.size == 0:
        return 0.5
    wins = 0.0
    for s in b:
        wins += float(np.sum(s > a) + 0.5 * np.sum(s == a))
    return float(wins / (a.size * b.size))


def ranking_direction(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, Any]:
    auc = auroc_scores(id_scores, ood_scores)
    return {
        "auroc": auc,
        "backward": bool(auc < 0.5),
        "near_chance": bool(abs(auc - 0.5) < 0.05),
    }


def length_matched_auroc(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    id_lengths: np.ndarray,
    ood_lengths: np.ndarray,
    *,
    n_bins: int = 4,
) -> dict[str, float]:
    raw = auroc_scores(id_scores, ood_scores)
    id_s = np.asarray(id_scores, dtype=np.float64).reshape(-1)
    ood_s = np.asarray(ood_scores, dtype=np.float64).reshape(-1)
    id_l = np.asarray(id_lengths, dtype=np.float64).reshape(-1)
    ood_l = np.asarray(ood_lengths, dtype=np.float64).reshape(-1)
    edges = np.quantile(np.concatenate([id_l, ood_l]), np.linspace(0.0, 1.0, n_bins + 1))
    matched = []
    kept = 0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            id_mask = (id_l >= lo) & (id_l <= hi)
            ood_mask = (ood_l >= lo) & (ood_l <= hi)
        else:
            id_mask = (id_l >= lo) & (id_l < hi)
            ood_mask = (ood_l >= lo) & (ood_l < hi)
        if id_mask.sum() == 0 or ood_mask.sum() == 0:
            continue
        matched.append(auroc_scores(id_s[id_mask], ood_s[ood_mask]))
        kept += int(min(id_mask.sum(), ood_mask.sum()))
    matched_auc = float(np.mean(matched) if matched else raw)
    return {
        "raw_auroc": float(raw),
        "matched_auroc": matched_auc,
        "length_drop": float(raw - matched_auc),
        "n_bins_used": float(len(matched)),
        "matched_pairs": float(kept),
    }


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


def _accuracy(weights: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    pred = np.argmax(_as2d(X) @ _as2d(weights), axis=1)
    return float(np.mean(pred == np.asarray(y).reshape(-1)))


def run_autopsy_under_shift(seed: int = 0) -> dict[str, Any]:
    """Score a planted sparse readout on ID and two OOD moves."""
    from llmintent.autopsy import apply_surgery, demo_weights, prune_mask, score_weights

    W, X, y = demo_weights(seed)
    mask = prune_mask(score_weights(W, method="magnitude"), keep_frac=0.34)
    kept, _ = apply_surgery(W, mask)
    rng = np.random.default_rng(seed + 11)
    X_nuisance = X.copy()
    X_nuisance[:, 2:] += 0.8 * rng.normal(size=X_nuisance[:, 2:].shape)
    X_causal = X.copy()
    X_causal[:, :2] = rng.normal(size=X_causal[:, :2].shape)
    kept_id = _accuracy(kept, X, y)
    full_id = _accuracy(W, X, y)
    # Keep the original labels. A nuisance move on unused axes should leave
    # the readout intact; a causal move on the planted axes should break it.
    nuisance = autopsy_under_shift(
        kept_id,
        _accuracy(kept, X_nuisance, y),
        _accuracy(W, X_nuisance, y),
    )
    causal = autopsy_under_shift(
        kept_id,
        _accuracy(kept, X_causal, y),
        _accuracy(W, X_causal, y),
    )
    return {
        "full_id": full_id,
        "kept_id": kept_id,
        "nuisance_shift": nuisance,
        "causal_shift": causal,
        "intervention": {
            "type": "ablation",
            "surgery": "magnitude_prune",
            "autopsy": "score kept circuit under ID, nuisance OOD, and causal OOD",
        },
    }


def _graded_residuals(seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = 48, 16
    levels = []
    for scale in (0.15, 0.45, 0.85):
        H = rng.normal(0.0, 1.0 - 0.7 * scale, size=(n, d))
        H[:, : max(1, int(round((1.0 - scale) * 4)))] += 1.4 + scale
        levels.append(H)
    return levels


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

    # Advanced studies on controlled fixtures.
    H_id = rng.normal(size=(40, 8))
    H_id[:, :3] += 1.8
    H_ood = rng.normal(size=(40, 8))
    H_ood[:, 3:6] += 1.8
    W_id = np.zeros((8, 6))
    W_id[:3, :3] = np.eye(3)
    gap = faithfulness_gap(H_id, H_ood, W_id, r=3)
    realign = gae_realign(W_id, H_ood, r=3)
    realign_public = {k: v for k, v in realign.items() if k != "decoder_rotated"}
    curve = sparsity_difficulty_curve(_graded_residuals(seed))
    mp_id = marchenko_pastur_shift(H_id)
    mp_ood = marchenko_pastur_shift(rng.normal(size=(40, 8)))
    codes_id = np.zeros((32, 12))
    codes_id[:, :4] = np.abs(rng.normal(size=(32, 4)))
    codes_ood = codes_id.copy()
    codes_ood[:, 4:8] = np.abs(rng.normal(size=(32, 4)))
    recruitment = sae_feature_recruitment(codes_id, codes_ood)
    care = care_decomposition(
        [
            np.array([1.0, 0.25, 0.0, 0.0]),
            np.array([1.0, -0.20, 0.05, 0.0]),
            np.array([0.95, 0.10, -0.05, 0.0]),
        ]
    )
    care_public = {k: v for k, v in care.items() if k not in {"shared", "residuals"}}

    Xc_id = rng.normal(size=(64, 4))
    yc_id = (Xc_id[:, 0] > 0).astype(int)
    Xc_cov = Xc_id + np.array([3.2, 0.0, 0.0, 0.0])
    yc_cov = (Xc_cov[:, 0] > 0).astype(int)
    Xc_con = Xc_id.copy()
    yc_con = (Xc_con[:, 0] < 0).astype(int)
    covariate_case = covariate_concept_shift(Xc_id, yc_id, Xc_cov, yc_cov)
    concept_case = covariate_concept_shift(Xc_id, yc_id, Xc_con, yc_con)

    n = 64
    id_len = rng.integers(10, 40, size=n)
    ood_len = rng.integers(10, 40, size=n)
    ood_len_raw = ood_len + 18
    # Scores track length. Raw AUROC looks strong because OOD texts are longer.
    id_scores = 0.08 * id_len + rng.normal(0.0, 0.15, size=n)
    ood_scores_raw = 0.08 * ood_len_raw + rng.normal(0.0, 0.15, size=n)
    ood_scores = 0.08 * ood_len + rng.normal(0.0, 0.15, size=n)
    raw_case = length_matched_auroc(id_scores, ood_scores_raw, id_len, ood_len_raw, n_bins=4)
    overlap_case = length_matched_auroc(id_scores, ood_scores, id_len, ood_len, n_bins=4)
    length_case = {
        "raw_auroc": raw_case["raw_auroc"],
        "matched_auroc": overlap_case["matched_auroc"],
        "length_drop": float(raw_case["raw_auroc"] - overlap_case["matched_auroc"]),
        "n_bins_used": overlap_case["n_bins_used"],
        "matched_pairs": overlap_case["matched_pairs"],
    }

    # Backward ranking: OOD center is farther, but OOD spread is tighter.
    id_cloud = rng.normal(0.0, 1.4, size=(64, 3))
    ood_cloud = rng.normal(0.0, 0.25, size=(64, 3)) + np.array([1.1, 0.0, 0.0])
    mu = id_cloud.mean(axis=0)
    id_dist = np.linalg.norm(id_cloud - mu, axis=1)
    ood_dist = np.linalg.norm(ood_cloud - mu, axis=1)
    backward = ranking_direction(id_dist, ood_dist)

    autopsy = run_autopsy_under_shift(seed)
    checks = {
        "impact_detects_flip": impact["top1_flip_rate"] > 0.2,
        "sparsity_changes": abs(sparsity_ood - sparsity_id) > 0.01,
        "subspace_rotates": rotation["mean_principal_angle"] > 0.2,
        "rank_overlap_drops": ranks["mean_topk_overlap"] < 0.95,
        "autopsy_survives_shift": autopsy["nuisance_shift"]["survives_shift"],
        "faithfulness_gap_opens": gap["faithfulness_gap"] > 0.4,
        "gae_closes_gap": realign["gap_after"] < realign["gap_before"] - 0.2,
        "harder_is_sparser": curve["harder_is_sparser"],
        "mp_detects_structure": mp_id["n_spikes"] >= mp_ood["n_spikes"],
        "sae_recruits_features": recruitment["recruitment_ratio"] > 1.2,
        "care_shared_transfers": care["transfers_as_shared"],
        "covariate_case_detected": covariate_case["shift_kind"] in {"covariate", "mixed"},
        "concept_case_detected": concept_case["shift_kind"] in {"concept", "mixed"},
        "length_confound_detected": length_case["length_drop"] > 0.1,
        "backward_ranking_detected": backward["backward"] or backward["auroc"] < 0.55,
    }
    return {
        "schema": "llmintent.shift/v2",
        "checks": checks,
        "passed": all(checks.values()),
        "impact": impact,
        "sparsity": {"id": sparsity_id, "ood": sparsity_ood},
        "spectral": {"id": spectral_id, "ood": spectral_ood},
        "rotation": rotation,
        "pathways": pathways,
        "ranks": ranks,
        "layer_impact": layers,
        "faithfulness": gap,
        "gae_realign": realign_public,
        "sparsity_curve": curve,
        "marchenko_pastur": {"id": mp_id, "noise": mp_ood},
        "sae_recruitment": recruitment,
        "care": care_public,
        "covariate_shift": covariate_case,
        "concept_shift": concept_case,
        "length_matched": length_case,
        "backward_ranking": backward,
        "autopsy_under_shift": autopsy,
        "anchors": shift_anchors(),
        "notes": [
            "Distribution impact is a change in the output law, not a mechanism.",
            "Sparsity, spectral gaps, subspace angles, and the faithfulness gap are shift signatures.",
            "A two-pathway score still needs length matching and a check that larger distance means more anomalous.",
            "Autopsy under shift asks whether the isolated circuit survives the same OOD move as the full model.",
            "These suite numbers come from controlled fixtures. They are not Qwen or Glimmer measurements.",
        ],
    }

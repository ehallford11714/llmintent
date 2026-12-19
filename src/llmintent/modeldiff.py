"""Model and checkpoint differencing with shared-feature alignment.

Crosscoder-style shared dictionaries, greedy feature correspondence, and
survival of features under quantization or scale change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from llmintent.science import SparseDictionary, fit_sparse_dictionary, superposition_metrics


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def _unit_rows(W: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(W, axis=1, keepdims=True)
    return W / np.clip(n, 1e-12, None)


@dataclass
class FeatureMatch:
    src: int
    dst: int
    cosine: float
    shared: bool


@dataclass
class ModelDiffReport:
    matches: list[FeatureMatch]
    mean_shared_cosine: float
    specific_src: list[int]
    specific_dst: list[int]
    checkpoint_delta: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matches": [m.__dict__ for m in self.matches],
            "mean_shared_cosine": self.mean_shared_cosine,
            "specific_src": self.specific_src,
            "specific_dst": self.specific_dst,
            "checkpoint_delta": self.checkpoint_delta,
            "notes": list(self.notes),
        }


def fit_crosscoder(
    H_a: np.ndarray,
    H_b: np.ndarray,
    *,
    n_features: int = 24,
    k: int = 4,
    seed: int = 0,
) -> SparseDictionary:
    """Fit one dictionary on concatenated paired residuals from two models."""
    A = _as2d(H_a)
    B = _as2d(H_b)
    n = min(len(A), len(B))
    paired = np.concatenate([A[:n], B[:n]], axis=1)
    return fit_sparse_dictionary(paired, n_features=n_features, k=k, seed=seed)


def match_features(
    decoder_a: np.ndarray,
    decoder_b: np.ndarray,
    *,
    shared_threshold: float = 0.7,
) -> list[FeatureMatch]:
    """Greedy one-to-one matching by absolute cosine."""
    A = _unit_rows(_as2d(decoder_a))
    B = _unit_rows(_as2d(decoder_b))
    # Align dims by truncation if needed
    d = min(A.shape[1], B.shape[1])
    sim = np.abs(A[:, :d] @ B[:, :d].T)
    matches: list[FeatureMatch] = []
    used_b: set[int] = set()
    order = np.dstack(np.unravel_index(np.argsort(-sim, axis=None), sim.shape))[0]
    used_a: set[int] = set()
    for i, j in order:
        i, j = int(i), int(j)
        if i in used_a or j in used_b:
            continue
        cos = float(sim[i, j])
        matches.append(FeatureMatch(src=i, dst=j, cosine=cos, shared=cos >= shared_threshold))
        used_a.add(i)
        used_b.add(j)
        if len(used_a) == A.shape[0] or len(used_b) == B.shape[0]:
            break
    return matches


def checkpoint_delta(H_early: np.ndarray, H_late: np.ndarray) -> float:
    A = _as2d(H_early)
    B = _as2d(H_late)
    n = min(len(A), len(B))
    d = min(A.shape[1], B.shape[1])
    return float(np.mean(np.linalg.norm(A[:n, :d] - B[:n, :d], axis=1)))


def quantization_survival(
    full: np.ndarray,
    quantized: np.ndarray,
    *,
    threshold: float = 0.9,
) -> dict[str, float]:
    A = _as2d(full)
    B = _as2d(quantized)
    n = min(len(A), len(B))
    d = min(A.shape[1], B.shape[1])
    cos = []
    for i in range(n):
        a, b = A[i, :d], B[i, :d]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        cos.append(float(np.dot(a, b) / max(na * nb, 1e-12)))
    mean_cos = float(np.mean(cos)) if cos else 0.0
    return {
        "mean_cosine": mean_cos,
        "survived": float(mean_cos >= threshold),
        "n": float(n),
    }


def compare_models(
    H_a: np.ndarray,
    H_b: np.ndarray,
    *,
    n_features: int = 16,
    seed: int = 0,
) -> ModelDiffReport:
    A = _as2d(H_a)
    B = _as2d(H_b)
    dict_a = fit_sparse_dictionary(A, n_features=n_features, seed=seed)
    dict_b = fit_sparse_dictionary(B, n_features=n_features, seed=seed + 1)
    matches = match_features(dict_a.decoder, dict_b.decoder)
    shared = [m.cosine for m in matches if m.shared]
    specific_src = [m.src for m in matches if not m.shared]
    specific_dst = [m.dst for m in matches if not m.shared]
    notes = [
        "Shared vs specific labels depend on the learned dictionary and threshold.",
        f"src superposition={superposition_metrics(dict_a.decoder)['mean_abs_cosine']:.3f}",
        f"dst superposition={superposition_metrics(dict_b.decoder)['mean_abs_cosine']:.3f}",
    ]
    return ModelDiffReport(
        matches=matches,
        mean_shared_cosine=float(np.mean(shared) if shared else 0.0),
        specific_src=specific_src,
        specific_dst=specific_dst,
        checkpoint_delta=checkpoint_delta(A, B),
        notes=notes,
    )

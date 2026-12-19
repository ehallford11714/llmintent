"""Autopsy: surgical weight pruning, then isolated study of the kept and excised tissue.

Surgery removes weights. Autopsy studies what remains and what was cut out,
separately, so a sparse circuit is not confused with the intact model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

RESEARCH_ANCHORS: list[dict[str, str]] = [
    {
        "id": "gao_weight_sparse",
        "cite": "Gao et al., Weight-sparse transformers have interpretable circuits, ICML 2026",
        "url": "https://proceedings.mlr.press/v306/gao26w.html",
        "use": "Prune to a small circuit, mean-ablate deleted nodes, test sufficiency and necessity.",
    },
    {
        "id": "discogp",
        "cite": "DiscoGP: Sheaf Discovery with Joint Computation Graph Pruning, EMNLP 2025",
        "url": "https://aclanthology.org/2025.emnlp-main.446/",
        "use": "Keep a sparse weight-and-edge skeleton that preserves a capability.",
    },
    {
        "id": "scalpel",
        "cite": "SCALPEL: Selective Capability Ablation via Low-rank Parameter Editing, arXiv:2601.07411",
        "url": "https://arxiv.org/abs/2601.07411",
        "use": "Surgically remove one capability while leaving others intact.",
    },
    {
        "id": "hatefi_prune",
        "cite": "Hatefi et al., Attribution-Guided Pruning for Insight and Control, arXiv:2506.13727",
        "url": "https://arxiv.org/abs/2506.13727",
        "use": "Use attribution to choose which weights to cut, then test the remaining model.",
    },
    {
        "id": "hap",
        "cite": "Hybrid Attribution and Pruning for Transformer Circuits, arXiv:2510.03282",
        "url": "https://arxiv.org/abs/2510.03282",
        "use": "Attribution proposes a subgraph; pruning extracts a faithful circuit.",
    },
    {
        "id": "break_it_down",
        "cite": "Csordas et al., Break It Down: Structural Compositionality in Neural Networks, 2023",
        "url": "https://arxiv.org/abs/2301.10884",
        "use": "Ablate modular subnetworks and ask whether other subnetworks still work.",
    },
]


def research_anchors() -> list[dict[str, str]]:
    return [dict(row) for row in RESEARCH_ANCHORS]


def _as2d(W: np.ndarray) -> np.ndarray:
    arr = np.asarray(W, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("weights must be 2D")
    return arr


def score_weights(weights: np.ndarray, *, method: str = "magnitude") -> np.ndarray:
    W = _as2d(weights)
    if method == "magnitude":
        return np.abs(W)
    if method == "attribution":
        # Column energy as a cheap attribution proxy when no gradient is supplied.
        col = np.linalg.norm(W, axis=0, keepdims=True)
        return np.abs(W) * col
    raise ValueError(f"unknown score method: {method}")


def prune_mask(scores: np.ndarray, *, keep_frac: float = 0.2) -> np.ndarray:
    flat = np.asarray(scores, dtype=np.float64).reshape(-1)
    k = max(1, int(round(float(keep_frac) * flat.size)))
    thresh = np.partition(flat, -k)[-k]
    return (np.asarray(scores) >= thresh).astype(np.float64)


def apply_surgery(weights: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (kept weights, excised weights)."""
    W = _as2d(weights)
    M = np.asarray(mask, dtype=np.float64)
    if M.shape != W.shape:
        raise ValueError("mask shape must match weights")
    kept = W * M
    excised = W * (1.0 - M)
    return kept, excised


def _task_score(weights: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    pred = X @ weights
    if pred.ndim == 1 or pred.shape[1] == 1:
        hat = pred.reshape(-1)
        return float(np.mean((hat - y.reshape(-1)) ** 2))
    labels = np.argmax(pred, axis=1)
    return float(np.mean(labels == y.reshape(-1)))


@dataclass
class AutopsyReport:
    keep_frac: float
    method: str
    full_score: float
    isolated_kept_score: float
    isolated_excised_score: float
    random_kept_score: float
    sufficiency: bool
    necessity: bool
    kept_sparsity: float
    notes: list[str] = field(default_factory=list)
    anchors: list[dict[str, str]] = field(default_factory=research_anchors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep_frac": self.keep_frac,
            "method": self.method,
            "full_score": self.full_score,
            "isolated_kept_score": self.isolated_kept_score,
            "isolated_excised_score": self.isolated_excised_score,
            "random_kept_score": self.random_kept_score,
            "sufficiency": self.sufficiency,
            "necessity": self.necessity,
            "kept_sparsity": self.kept_sparsity,
            "notes": list(self.notes),
            "anchors": list(self.anchors),
        }


def study_in_isolation(
    weights: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    *,
    keep_frac: float = 0.25,
    method: str = "magnitude",
    seed: int = 0,
    higher_is_better: bool = True,
) -> AutopsyReport:
    """Prune, then score the kept circuit and the excised complement alone."""
    W = _as2d(weights)
    scores = score_weights(W, method=method)
    mask = prune_mask(scores, keep_frac=keep_frac)
    kept, excised = apply_surgery(W, mask)
    rng = np.random.default_rng(seed)
    rand = (rng.random(W.shape) < keep_frac).astype(np.float64)
    if rand.sum() < 1:
        rand.reshape(-1)[0] = 1.0
    rand_kept = W * rand

    full = _task_score(W, X, y)
    kept_score = _task_score(kept, X, y)
    excised_score = _task_score(excised, X, y)
    random_score = _task_score(rand_kept, X, y)
    if higher_is_better:
        sufficiency = kept_score >= 0.9 * full and kept_score > random_score
        necessity = excised_score < kept_score
    else:
        sufficiency = kept_score <= 1.1 * full and kept_score < random_score
        necessity = excised_score > kept_score
    return AutopsyReport(
        keep_frac=float(keep_frac),
        method=method,
        full_score=full,
        isolated_kept_score=kept_score,
        isolated_excised_score=excised_score,
        random_kept_score=random_score,
        sufficiency=bool(sufficiency),
        necessity=bool(necessity),
        kept_sparsity=float(1.0 - mask.mean()),
        notes=[
            "Surgery is the prune. Autopsy scores the kept tissue and the excised tissue separately.",
            "A kept circuit is sufficient only if it beats a random mask of the same size.",
            "Necessity fails if the excised complement still solves the task, which can indicate self-repair or a redundant copy.",
            "Zero ablation can create a new lottery-ticket solution; treat isolated scores as surgical findings, not a full mechanism proof.",
        ],
    )


def demo_weights(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A planted sparse readout: only the first two input axes matter."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.05, size=(6, 3))
    W[0] = np.array([2.0, -1.0, 0.2])
    W[1] = np.array([-1.5, 1.8, 0.1])
    X = rng.normal(size=(64, 6))
    y = np.argmax(X @ W, axis=1)
    return W, X, y


def run_autopsy_suite(seed: int = 0) -> dict[str, Any]:
    W, X, y = demo_weights(seed)
    report = study_in_isolation(W, X, y, keep_frac=0.34, method="magnitude", seed=seed)
    return {
        "schema": "llmintent.autopsy/v1",
        "passed": bool(report.sufficiency and report.necessity),
        "report": report.to_dict(),
        "intervention": {
            "type": "ablation",
            "surgery": "magnitude_prune",
            "autopsy": "score kept and excised weights in isolation",
        },
    }

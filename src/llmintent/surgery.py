"""Surgical interventions: excision, transplant, node analysis, and chunking.

Excision removes a node or path. Transplant grafts a donor state into a base
run. Node analysis scores units at several granularities. Chunking segments
residual trajectories into recurring concept units.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

SURGERY_ANCHORS: list[dict[str, str]] = [
    {
        "id": "activation_patching",
        "cite": "Heimersheim & Nanda, How to use and interpret activation patching, arXiv:2404.15255",
        "rationale": "Transplant is activation patching: replace a base activation with a counterfactual donor activation and measure the output change.",
    },
    {
        "id": "actionable_mi",
        "cite": "Locate, Steer, and Improve, arXiv:2601.14004",
        "rationale": "Excision is ablation and transplant is patching; both are do-interventions on an internal object.",
    },
    {
        "id": "node_pruning",
        "cite": "Multi-Granular Node Pruning for Causal Circuit Discovery, arXiv:2512.10903",
        "rationale": "Node analysis scores blocks, heads, and neurons separately so coarse units do not hide unnecessary fine units.",
    },
    {
        "id": "ipe",
        "cite": "IPE: Isolating Path Effects, BlackboxNLP 2025",
        "rationale": "Path excision removes one computational path rather than a bundle of shared edges.",
    },
    {
        "id": "neural_chunking",
        "cite": "Concept-Guided Interpretability via Neural Chunking, arXiv:2505.11576",
        "rationale": "Chunking segments population activity into recurring concept units that can later be grafted.",
    },
]


def surgery_anchors() -> list[dict[str, str]]:
    return [dict(row) for row in SURGERY_ANCHORS]


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def excise_nodes(
    state: np.ndarray,
    nodes: Sequence[int],
    *,
    mode: str = "zero",
    baseline: np.ndarray | None = None,
) -> np.ndarray:
    """Excise nodes by zero or mean ablation."""
    out = np.asarray(state, dtype=np.float64).copy()
    idx = [int(i) for i in nodes]
    if mode == "zero":
        out[..., idx] = 0.0
    elif mode == "mean":
        if baseline is None:
            fill = float(np.mean(out))
            out[..., idx] = fill
        else:
            base = np.asarray(baseline, dtype=np.float64)
            out[..., idx] = np.mean(base[..., idx], axis=0)
    else:
        raise ValueError(f"unknown excision mode: {mode}")
    return out


def excise_path(states: Sequence[np.ndarray], path: Sequence[int]) -> list[np.ndarray]:
    """IPE-style path excision: zero the path coordinate at every step."""
    out = []
    for step, coord in enumerate(path):
        h = np.asarray(states[min(step, len(states) - 1)], dtype=np.float64).copy()
        h[int(coord)] = 0.0
        out.append(h)
    return out


def transplant_nodes(
    base: np.ndarray,
    donor: np.ndarray,
    nodes: Sequence[int],
) -> np.ndarray:
    """Graft donor node values into the base state."""
    out = np.asarray(base, dtype=np.float64).copy()
    src = np.asarray(donor, dtype=np.float64)
    idx = [int(i) for i in nodes]
    out[..., idx] = src[..., idx]
    return out


def node_analysis(
    states: np.ndarray,
    labels: np.ndarray,
    *,
    granularity: str = "neuron",
    groups: dict[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Score nodes by label correlation at neuron, head, or block granularity."""
    H = _as2d(states)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if H.shape[0] != y.size:
        raise ValueError("states and labels must align")
    scores = np.abs((H - H.mean(0)).T @ (y - y.mean()) / max(len(y) - 1, 1))
    if granularity == "neuron" or not groups:
        ranked = list(np.argsort(-scores))
        return {
            "granularity": "neuron",
            "scores": scores.tolist(),
            "rank": ranked,
            "top_node": int(ranked[0]),
        }
    grouped = {}
    for name, idx in groups.items():
        grouped[name] = float(np.mean(scores[list(idx)]))
    ranked = sorted(grouped, key=grouped.get, reverse=True)
    return {
        "granularity": granularity,
        "scores": grouped,
        "rank": ranked,
        "top_node": ranked[0],
    }


def chunk_trajectory(
    trajectory: np.ndarray,
    *,
    n_chunks: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Unsupervised chunk discovery on a residual trajectory."""
    H = _as2d(trajectory)
    rng = np.random.default_rng(seed)
    k = max(1, min(int(n_chunks), H.shape[0]))
    centers = H[rng.choice(H.shape[0], size=k, replace=False)].copy()
    labels = np.zeros(H.shape[0], dtype=np.int64)
    for _ in range(20):
        dist = ((H[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = dist.argmin(axis=1)
        for i in range(k):
            members = H[labels == i]
            if len(members):
                centers[i] = members.mean(0)
    # Recurrence: how often consecutive steps stay in the same chunk.
    stay = float(np.mean(labels[1:] == labels[:-1])) if len(labels) > 1 else 1.0
    return {
        "labels": labels.tolist(),
        "n_chunks": k,
        "centers": centers.tolist(),
        "stay_rate": stay,
        "chunk_sizes": [int(np.sum(labels == i)) for i in range(k)],
    }


def graft_chunk(
    base: np.ndarray,
    donor_chunk: np.ndarray,
    steps: Sequence[int],
) -> np.ndarray:
    """Transplant a donor chunk onto selected trajectory steps."""
    out = np.asarray(base, dtype=np.float64).copy()
    chunk = np.asarray(donor_chunk, dtype=np.float64).reshape(-1)
    for t in steps:
        out[int(t)] = chunk
    return out


def run_surgery_suite(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    # Planted node 0 carries the label.
    y = rng.choice([-1.0, 1.0], size=40)
    H = rng.normal(size=(40, 6))
    H[:, 0] = y
    base = np.array([1.0, 0.2, 0.0, 0.0, 0.0, 0.0])
    donor = np.array([-1.0, 0.2, 0.0, 0.0, 0.0, 0.0])

    excised = excise_nodes(base, [0], mode="zero")
    transplanted = transplant_nodes(base, donor, [0])
    nodes = node_analysis(H, y, granularity="neuron")
    grouped = node_analysis(
        H,
        y,
        granularity="block",
        groups={"signal": [0, 1], "noise": [2, 3, 4, 5]},
    )
    traj = np.vstack([np.tile(base, (6, 1)), np.tile(donor, (6, 1))])
    chunks = chunk_trajectory(traj, n_chunks=2, seed=seed)
    grafted = graft_chunk(traj, donor, steps=[0, 1, 2])

    excision_effect = float(base[0] - excised[0])
    transplant_effect = float(transplanted[0] - base[0])
    checks = {
        "excision_zeros_signal": abs(excised[0]) < 1e-12 and excision_effect > 0.5,
        "transplant_moves_signal": transplanted[0] == donor[0] and abs(transplant_effect) > 0.5,
        "node_finds_signal": nodes["top_node"] == 0,
        "block_ranks_signal": grouped["top_node"] == "signal",
        "chunks_split_regimes": chunks["n_chunks"] == 2 and len(set(chunks["labels"])) == 2,
        "graft_writes_chunk": np.allclose(grafted[0], donor),
    }
    return {
        "schema": "llmintent.surgery/v1",
        "checks": checks,
        "passed": all(checks.values()),
        "excision": {"effect": excision_effect, "mode": "zero", "nodes": [0]},
        "transplant": {"effect": transplant_effect, "nodes": [0]},
        "nodes": nodes,
        "blocks": grouped,
        "chunks": {k: v for k, v in chunks.items() if k != "centers"},
        "anchors": surgery_anchors(),
        "intervention": {
            "excision": {"type": "ablation", "nodes": [0]},
            "transplant": {"type": "patch", "nodes": [0]},
        },
    }

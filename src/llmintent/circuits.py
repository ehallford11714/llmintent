"""Cross-layer transcoders, sparse features, and attribution graphs.

Inspired by CLT-Forge (arXiv:2603.21014) and sparse-feature circuit tracing.
This module is a local, array-first implementation: it does not require a
distributed training cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from llmintent.science import SparseDictionary, fit_sparse_dictionary, interchange_intervention


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


@dataclass
class CrossLayerTranscoder:
    """Sparse map from residual stream at layer L to the next residual / MLP write."""

    dictionary: SparseDictionary
    source_layer: int
    target_layer: int

    def features(self, residual: np.ndarray) -> np.ndarray:
        return self.dictionary.encode(residual)

    def predict(self, residual: np.ndarray) -> np.ndarray:
        return self.dictionary.reconstruct(residual)


def fit_cross_layer_transcoder(
    source: np.ndarray,
    target: np.ndarray,
    *,
    source_layer: int,
    target_layer: int,
    n_features: int = 24,
    k: int = 4,
    seed: int = 0,
) -> CrossLayerTranscoder:
    """Fit a transcoder that reconstructs ``target`` from sparse codes of ``source``."""
    src = _as2d(source)
    tgt = _as2d(target)
    if src.shape[0] != tgt.shape[0]:
        raise ValueError("CLT requires paired rows")
    dictionary = fit_sparse_dictionary(src, n_features=n_features, k=k, seed=seed)
    codes = dictionary.encode(src)
    gram = codes.T @ codes + 1e-3 * np.eye(codes.shape[1])
    write = np.linalg.solve(gram, codes.T @ tgt).T  # (d_tgt, n_features)
    dictionary.decoder = write.T
    dictionary.reconstruction_mse = float(np.mean((codes @ dictionary.decoder - tgt) ** 2))
    return CrossLayerTranscoder(dictionary, source_layer, target_layer)


@dataclass
class AttributionGraph:
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": self.nodes, "edges": self.edges, "notes": list(self.notes)}


def feature_attribution_graph(
    layer_residuals: Sequence[np.ndarray],
    *,
    n_features: int = 16,
    k: int = 3,
    edge_threshold: float = 0.05,
    seed: int = 0,
) -> AttributionGraph:
    """Build a sparse feature-to-feature graph across consecutive layers."""
    dicts: list[SparseDictionary] = []
    codes: list[np.ndarray] = []
    nodes: list[dict[str, Any]] = []
    for layer, H in enumerate(layer_residuals):
        sae = fit_sparse_dictionary(H, n_features=n_features, k=k, seed=seed + layer)
        z = sae.encode(H)
        dicts.append(sae)
        codes.append(z)
        for f in range(z.shape[1]):
            nodes.append(
                {
                    "id": f"L{layer}F{f}",
                    "layer": layer,
                    "feature": f,
                    "mean_activation": float(np.mean(np.abs(z[:, f]))),
                }
            )
    edges: list[dict[str, Any]] = []
    for layer in range(len(codes) - 1):
        a = codes[layer]
        b = codes[layer + 1]
        a_c = a - a.mean(0, keepdims=True)
        b_c = b - b.mean(0, keepdims=True)
        denom = np.clip(np.linalg.norm(a_c, axis=0)[:, None] * np.linalg.norm(b_c, axis=0)[None, :], 1e-12, None)
        corr = (a_c.T @ b_c) / max(a.shape[0] - 1, 1) / denom * max(a.shape[0] - 1, 1)
        # cosine of feature activation traces
        for i in range(a.shape[1]):
            for j in range(b.shape[1]):
                w = float(corr[i, j]) if np.isfinite(corr[i, j]) else 0.0
                if abs(w) >= edge_threshold:
                    edges.append(
                        {
                            "src": f"L{layer}F{i}",
                            "dst": f"L{layer + 1}F{j}",
                            "weight": w,
                        }
                    )
    return AttributionGraph(
        nodes=nodes,
        edges=edges,
        notes=[
            "Edges are correlational feature traces unless validated by ablation.",
            "Sparse codes are exploratory dictionaries, not guaranteed monosemantic units.",
        ],
    )


def prune_attribution_graph(graph: AttributionGraph, *, min_abs_weight: float = 0.15) -> AttributionGraph:
    kept = [e for e in graph.edges if abs(float(e["weight"])) >= min_abs_weight]
    used = {e["src"] for e in kept} | {e["dst"] for e in kept}
    nodes = [n for n in graph.nodes if n["id"] in used] or graph.nodes
    return AttributionGraph(nodes=nodes, edges=kept, notes=list(graph.notes) + [f"pruned |w|<{min_abs_weight}"])


def validate_circuit_by_ablation(
    residuals: np.ndarray,
    feature_indices: Sequence[int],
    scorer: Any,
) -> dict[str, float]:
    """Zero circuit coordinates and measure score drop."""
    base = float(scorer(residuals))
    ablated = np.asarray(residuals, dtype=np.float64).copy()
    ablated[..., list(feature_indices)] = 0.0
    after = float(scorer(ablated))
    return {"base": base, "ablated": after, "drop": base - after}


def token_to_token_pathway(
    attention: np.ndarray,
    residual_delta: np.ndarray,
) -> dict[str, Any]:
    """Token-to-token pathway scores: attention weight times residual write norm.

    ``attention`` is ``(heads, tgt, src)`` or ``(tgt, src)``.
    ``residual_delta`` is ``(tgt, d)``.
    """
    attn = np.asarray(attention, dtype=np.float64)
    if attn.ndim == 3:
        attn = attn.mean(axis=0)
    delta = np.asarray(residual_delta, dtype=np.float64)
    write = np.linalg.norm(delta, axis=-1)
    scores = attn * write[:, None]
    src = int(np.unravel_index(np.argmax(scores), scores.shape)[1]) if scores.size else 0
    tgt = int(np.unravel_index(np.argmax(scores), scores.shape)[0]) if scores.size else 0
    return {
        "scores": scores,
        "top_edge": {"src": src, "tgt": tgt, "score": float(scores[tgt, src]) if scores.size else 0.0},
    }


def map_circuit_to_direction(graph: AttributionGraph, feature_decoders: np.ndarray, direction: np.ndarray) -> list[dict[str, Any]]:
    """Rank graph nodes by decoder alignment with a J-space / kernel direction."""
    W = _as2d(feature_decoders)
    d = np.asarray(direction, dtype=np.float64).reshape(-1)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    rows = []
    for i, node in enumerate(graph.nodes):
        if i >= W.shape[0]:
            break
        vec = W[i]
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        rows.append({"id": node["id"], "alignment": float(np.dot(vec[: d.size], d[: vec.size]))})
    rows.sort(key=lambda r: abs(r["alignment"]), reverse=True)
    return rows


def patch_feature(base: np.ndarray, source: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    return interchange_intervention(base, source, indices)

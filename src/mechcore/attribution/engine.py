"""Node, edge, path, and feature attribution."""

from __future__ import annotations

from typing import Any

import numpy as np

from mechcore.core.node import NodeRef
from mechcore.interventions.ops import Ablate


def attribute_nodes(model: Any, prompt: str, *, mode: str = "zero") -> dict[str, Any]:
    clean = model.trace(prompt)
    base = float(np.max(clean.logits))
    rows = []
    for layer in range(getattr(model, "n_layers", 0)):
        ref = NodeRef(layer=layer, component="residual", tensor="post")
        dirty = model.intervene(prompt, [Ablate(target=ref, mode=mode)])
        effect = base - float(np.max(dirty.logits))
        rows.append({"node": ref.key(), "effect": effect})
    rows.sort(key=lambda r: abs(r["effect"]), reverse=True)
    return {"method": "activation_ablation", "nodes": rows, "top": rows[0]["node"] if rows else None}


def attribute_edges(model: Any, prompt: str) -> dict[str, Any]:
    graph = model.extract_graph(granularity="block") if hasattr(model, "extract_graph") else model.graph
    node_attr = {row["node"]: row["effect"] for row in attribute_nodes(model, prompt)["nodes"]}
    edges = []
    for edge in graph.edges:
        src = abs(node_attr.get(edge.source, 0.0))
        tgt = abs(node_attr.get(edge.target, 0.0))
        edges.append({"edge": edge.key(), "score": 0.5 * (src + tgt), "kind": edge.kind})
    edges.sort(key=lambda r: r["score"], reverse=True)
    return {"method": "eap_proxy", "edges": edges, "top": edges[0]["edge"] if edges else None}


def attribute_path(model: Any, prompt: str, path: list[str]) -> dict[str, Any]:
    nodes = attribute_nodes(model, prompt)["nodes"]
    lookup = {row["node"]: row["effect"] for row in nodes}
    scores = [lookup.get(key, 0.0) for key in path]
    return {"path": path, "scores": scores, "sum": float(np.sum(scores))}

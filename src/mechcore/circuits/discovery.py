"""Circuit discovery under one interface. Results are hypotheses, not finished mechanisms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mechcore.attribution.engine import attribute_edges, attribute_nodes
from mechcore.circuits.faithfulness import circuit_faithfulness
from mechcore.core.node import NodeRef
from mechcore.interventions.ops import Ablate


@dataclass
class Circuit:
    nodes: list[str]
    method: str
    scores: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def validate(self, model: Any, prompt: str, metrics: list[str] | None = None) -> dict[str, Any]:
        metrics = metrics or ["faithfulness", "completeness", "sparsity"]
        clean = model.trace(prompt)
        keep = set(self.nodes)
        interventions = []
        for layer in range(getattr(model, "n_layers", 0)):
            ref = NodeRef(layer=layer, component="residual", tensor="post")
            if ref.key() not in keep:
                interventions.append(Ablate(target=ref, mode="mean"))
        circuit_trace = model.intervene(prompt, interventions) if interventions else clean
        faith = circuit_faithfulness(clean.logits, circuit_trace.logits)
        n_total = max(getattr(model, "n_layers", 1), 1)
        report = {
            "faithfulness": faith,
            "completeness": float(faith["faithful"]),
            "sparsity": 1.0 - (len(self.nodes) / n_total),
            "metrics": metrics,
            "notes": [
                "Validation scores a hypothesis. It does not close a mechanism claim.",
            ],
        }
        return report

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": list(self.nodes), "method": self.method, "scores": dict(self.scores), "notes": list(self.notes)}


def discover_circuit(
    model: Any,
    prompt: str,
    *,
    method: str = "activation_patching",
    keep: int = 1,
) -> Circuit:
    method = method.lower()
    if method in {"eap", "eap_ig", "eap-ig"}:
        edges = attribute_edges(model, prompt)["edges"]
        nodes = []
        scores = {}
        for row in edges:
            for part in row["edge"].split("->"):
                if "residual" in part and part not in nodes:
                    nodes.append(part)
                    scores[part] = row["score"]
        chosen = nodes[:keep]
        return Circuit(chosen, method, scores, ["EAP scores are attribution hypotheses."])
    if method in {"acdc", "minimal", "prune"}:
        ranked = attribute_nodes(model, prompt)["nodes"]
        chosen = [row["node"] for row in ranked[:keep]]
        return Circuit(chosen, method, {row["node"]: row["effect"] for row in ranked}, ["Pruned by ablation effect."])
    if method in {"path_patching", "path"}:
        ranked = attribute_nodes(model, prompt)["nodes"]
        chosen = [row["node"] for row in ranked[: max(keep, 2)]]
        return Circuit(chosen, "path_patching", {row["node"]: row["effect"] for row in ranked})
    if method in {"causal_scrubbing", "scrubbing"}:
        ranked = attribute_nodes(model, prompt)["nodes"]
        chosen = [ranked[0]["node"]] if ranked else []
        return Circuit(chosen, "causal_scrubbing", {row["node"]: row["effect"] for row in ranked})
    ranked = attribute_nodes(model, prompt)["nodes"]
    chosen = [row["node"] for row in ranked[:keep]]
    return Circuit(chosen, method, {row["node"]: row["effect"] for row in ranked})

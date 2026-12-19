"""Structural causal model over computational sites."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from mechcore.core.graph import ComputationalGraph


@dataclass
class StructuralCausalModel:
    graph: ComputationalGraph
    equations: dict[str, Callable[..., Any]] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)

    def estimate_effect(
        self,
        *,
        treatment: str,
        outcome_fn: Callable[[dict[str, Any]], float],
        baseline: dict[str, Any],
        intervened: dict[str, Any],
        population: str = "provided traces",
    ) -> dict[str, Any]:
        y0 = float(outcome_fn(baseline))
        y1 = float(outcome_fn(intervened))
        return {
            "estimand": f"E[Y | do({treatment})]",
            "treatment": treatment,
            "effect": y1 - y0,
            "baseline": y0,
            "intervened": y1,
            "population": population,
            "assumptions": list(self.assumptions)
            or [
                "The recorded graph is the computational dependency structure.",
                "The intervention changes only the named treatment site.",
            ],
        }

    def counterfactual(self, factual: dict[str, Any], intervention: dict[str, Any]) -> dict[str, Any]:
        out = dict(factual)
        out.update(intervention)
        out["query"] = "Y_{X <- x'}(u)"
        return out


def scm_from_graph(graph: ComputationalGraph) -> StructuralCausalModel:
    return StructuralCausalModel(
        graph=graph,
        assumptions=[
            "Nodes are computational states.",
            "Edges are read/write dependencies, not yet identified behavioral causes.",
        ],
    )

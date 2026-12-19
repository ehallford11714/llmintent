"""Pairwise and higher-order causal interactions."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Callable, Sequence

import numpy as np


def interaction(delta_ab: float, delta_a: float, delta_b: float) -> float:
    return float(delta_ab) - float(delta_a) - float(delta_b)


def causal_interactions(
    nodes: Sequence[str],
    effect_fn: Callable[[tuple[str, ...]], float],
    *,
    order: int = 2,
) -> dict[str, Any]:
    nodes = list(nodes)
    singles = {node: float(effect_fn((node,))) for node in nodes}
    rows = []
    max_order = max(2, min(int(order), len(nodes)))
    for k in range(2, max_order + 1):
        for combo in combinations(nodes, k):
            joint = float(effect_fn(combo))
            if k == 2:
                score = interaction(joint, singles[combo[0]], singles[combo[1]])
            else:
                score = joint - sum(singles[n] for n in combo)
            kind = "synergy" if score > 0.05 else "redundancy" if score < -0.05 else "additive"
            rows.append({"nodes": list(combo), "order": k, "joint": joint, "interaction": score, "kind": kind})
    return {
        "order": max_order,
        "singles": singles,
        "interactions": rows,
        "n": len(rows),
        "mean_abs_interaction": float(np.mean([abs(r["interaction"]) for r in rows])) if rows else 0.0,
    }

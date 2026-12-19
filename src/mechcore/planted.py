"""Planted causal mechanisms used as ground truth for recovery tests."""

from __future__ import annotations

import numpy as np


def mediation_data(n: int = 128, seed: int = 0) -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    m = 0.8 * x + rng.normal(0.0, 0.05, size=n)
    y = 0.3 * x + 0.7 * m
    return {
        "x": x,
        "m": m,
        "y": y,
        "direct": 0.3,
        "indirect": 0.56,
        "total": 0.86,
    }


def redundant_pair_effect(nodes: tuple[str, ...]) -> float:
    names = set(nodes)
    if names == {"A", "B"}:
        return 1.0
    if names & {"A", "B"}:
        return 0.1
    return 0.0


def dose_curve(alpha: float) -> float:
    return float(np.tanh(alpha))

"""Unified attribution result. Approximations stay labeled."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AttributionResult:
    source: str
    target: str
    method: str
    score: float
    approximation: bool
    uncertainty: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "method": self.method,
            "score": self.score,
            "approximation": self.approximation,
            "uncertainty": dict(self.uncertainty),
            "provenance": dict(self.provenance),
            "causal": not self.approximation,
        }


def gradient_times_activation(activation: Any, gradient: Any, *, source: str, target: str) -> AttributionResult:
    import numpy as np

    score = float(np.sum(np.asarray(activation) * np.asarray(gradient)))
    return AttributionResult(
        source=source,
        target=target,
        method="grad_x_act",
        score=score,
        approximation=True,
        provenance={"note": "Gradient attribution is an approximation, not an intervention."},
    )

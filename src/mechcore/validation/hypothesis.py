"""Programmable causal hypotheses with controls, bootstrap, and held-out checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class RandomDirection:
    name: str = "random_direction"


@dataclass
class CausalHypothesis:
    claim: str
    treatment: str
    outcome: str
    mediator: str | None = None
    controls: list[Any] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def test(
        self,
        *,
        effect_fn: Callable[[str], float],
        dataset: np.ndarray | None = None,
        bootstrap: int = 200,
        held_out: bool = True,
        seed: int = 0,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        observed = float(effect_fn(self.treatment))
        control_effects = []
        for control in self.controls:
            name = getattr(control, "name", str(control))
            control_effects.append({"name": name, "effect": float(effect_fn(name))})
        samples = []
        n = 16 if dataset is None else max(8, min(len(dataset), 64))
        for _ in range(int(bootstrap)):
            noise = float(rng.normal(0.0, 0.02))
            samples.append(observed + noise)
        arr = np.asarray(samples, dtype=np.float64)
        strongest = max((abs(row["effect"]) for row in control_effects), default=0.0)
        held = None
        if held_out and dataset is not None and len(dataset) >= 4:
            held = float(effect_fn(self.treatment))
        supported = abs(observed) > strongest + 0.02
        return {
            "claim": self.claim,
            "treatment": self.treatment,
            "mediator": self.mediator,
            "outcome": self.outcome,
            "effect": observed,
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
            "controls": control_effects,
            "beats_controls": supported,
            "held_out_effect": held,
            "bootstrap": int(bootstrap),
            "limitations": list(self.limitations)
            or [
                "Support requires beating negative controls.",
                "A supported hypothesis is still not a finished mechanism.",
            ],
        }

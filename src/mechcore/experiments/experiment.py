"""Controlled comparison of computational trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mechcore.core.observable import Observable
from mechcore.core.trace import Trace
from mechcore.experiments.uncertainty import bootstrap_delta
from mechcore.storage.provenance import Provenance


def _scalar(value: Any) -> float:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 1:
        return float(arr.reshape(-1)[0])
    return float(np.linalg.norm(arr))


@dataclass
class ExperimentResult:
    baseline: Any
    intervened: Any
    delta: float
    effect_size: float
    controls: dict[str, Any] = field(default_factory=dict)
    uncertainty: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def _dump(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return value.tolist()
            return value

        return {
            "baseline": _dump(self.baseline),
            "intervened": _dump(self.intervened),
            "delta": self.delta,
            "effect_size": self.effect_size,
            "controls": self.controls,
            "uncertainty": self.uncertainty,
            "provenance": self.provenance,
            "notes": list(self.notes),
        }


@dataclass
class Experiment:
    model_id: str
    prompt: str
    observable: Observable = field(default_factory=Observable.last_logits)
    seed: int = 0

    def compare(
        self,
        baseline: Trace,
        intervened: Trace,
        *,
        control_traces: dict[str, Trace] | None = None,
        interventions: list[dict[str, Any]] | None = None,
    ) -> ExperimentResult:
        base = self.observable.measure(baseline)
        new = self.observable.measure(intervened)
        delta = _scalar(new) - _scalar(base)
        scale = max(abs(_scalar(base)), 1e-8)
        controls = {}
        for name, trace in (control_traces or {}).items():
            ctrl = self.observable.measure(trace)
            controls[name] = {
                "value": np.asarray(ctrl).tolist() if isinstance(ctrl, np.ndarray) else ctrl,
                "delta": _scalar(ctrl) - _scalar(base),
            }
        uncertainty = bootstrap_delta(
            np.atleast_1d(np.asarray(base, dtype=np.float64)),
            np.atleast_1d(np.asarray(new, dtype=np.float64)),
            seed=self.seed,
        )
        notes = [
            "Delta is an intervention effect on the chosen observable.",
            "A computational dependency is not yet a causal explanation of behavior.",
        ]
        if controls:
            strongest = max(abs(row["delta"]) for row in controls.values())
            if abs(delta) <= strongest:
                notes.append("The intervention effect does not beat the strongest negative control.")
        return ExperimentResult(
            baseline=base,
            intervened=new,
            delta=float(delta),
            effect_size=float(delta / scale),
            controls=controls,
            uncertainty=uncertainty,
            provenance=Provenance(
                model_id=self.model_id,
                prompt=self.prompt,
                interventions=list(interventions or []),
                seed=self.seed,
            ).to_dict(),
            notes=notes,
        )

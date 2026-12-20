"""Compile interventions into a cache-aware execution plan."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mechcore.core.node import NodeRef
from mechcore.interventions.ops import Intervention
from mechcore.model import ArrayModel


@dataclass
class ExecutionPlan:
    model: ArrayModel
    prompt: str
    interventions: list[Intervention]
    optimize: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def execute(self) -> dict[str, Any]:
        clean = self.model.trace(self.prompt)
        donor_cache = {key: state.value for key, state in clean.states.items()}
        results = []
        forwards = 1
        for item in self.interventions:
            dirty = self.model.intervene(self.prompt, [item])
            forwards += 1
            results.append(
                {
                    "target": item.target.key(),
                    "kind": item.kind,
                    "top": int(dirty.logits.argmax()),
                    "delta": float(dirty.logits.max() - clean.logits.max()),
                }
            )
        reused = "cache_reuse" in self.optimize
        return {
            "n_interventions": len(self.interventions),
            "forwards": forwards,
            "cache_reuse": reused,
            "donor_sites": len(donor_cache) if reused else 0,
            "results": results,
            "notes": [
                "Cache reuse is valid only for the clean donor trace.",
                "Each intervention still runs a forward pass on this offline stack.",
            ],
        }


def compile_experiment(
    model: ArrayModel,
    *,
    prompt: str,
    interventions: list[Intervention],
    optimize: list[str] | None = None,
) -> ExecutionPlan:
    return ExecutionPlan(model=model, prompt=prompt, interventions=interventions, optimize=list(optimize or []))


def estimate_resources(*, capture: str = "residual", sequence_length: int = 128, batch_size: int = 1, width: int = 8, layers: int = 3) -> dict[str, Any]:
    sites = layers if capture != "all" else layers * 4
    bytes_est = batch_size * sequence_length * width * sites * 8
    return {
        "capture": capture,
        "sequence_length": sequence_length,
        "batch_size": batch_size,
        "estimated_bytes": int(bytes_est),
        "device": "cpu",
        "notes": ["Estimate is for the offline residual stack unless a live model is supplied."],
    }

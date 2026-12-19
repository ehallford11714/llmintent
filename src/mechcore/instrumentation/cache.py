"""Activation cache with a reuse contract. Interventions never reuse a clean run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mechcore.core.trace import Trace
from mechcore.storage.provenance import hash_payload


@dataclass(frozen=True)
class CaptureContract:
    model_id: str
    sites: tuple[str, ...]
    prompt: str
    intervention_id: str | None = None
    dtype: str = "float64"

    def key(self) -> str:
        return hash_payload(
            {
                "model": self.model_id,
                "sites": list(self.sites),
                "prompt": self.prompt,
                "intervention": self.intervention_id,
                "dtype": self.dtype,
            }
        )


@dataclass
class ActivationCache:
    records: dict[str, Trace] = field(default_factory=dict)

    def get(self, contract: CaptureContract) -> Trace | None:
        if contract.intervention_id is not None:
            return None
        return self.records.get(contract.key())

    def put(self, contract: CaptureContract, trace: Trace) -> Trace:
        self.records[contract.key()] = trace
        return trace

    def clear(self) -> None:
        self.records.clear()

    def to_dict(self) -> dict[str, Any]:
        return {"n": len(self.records), "keys": list(self.records)}

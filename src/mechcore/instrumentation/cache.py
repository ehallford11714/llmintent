"""Activation cache with a reuse contract. Interventions never reuse a clean run."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mechcore.core.node import NodeRef
from mechcore.core.state import State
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


def _compress_trace(trace: Trace, *, decimals: int = 5) -> Trace:
    packed = Trace(prompt=trace.prompt, logits=None if trace.logits is None else np.round(trace.logits, decimals), meta=dict(trace.meta))
    packed.meta["compressed"] = True
    for state in trace:
        packed.add(State(state.ref, np.round(state.value, decimals), kind=state.kind, meta=dict(state.meta)))
    return packed


@dataclass
class ActivationCache:
    records: dict[str, Trace] = field(default_factory=dict)
    disk_dir: str | None = None
    compress: bool = False
    lazy: bool = False
    sites: tuple[str, ...] | None = None

    def get(self, contract: CaptureContract) -> Trace | None:
        if contract.intervention_id is not None:
            return None
        hit = self.records.get(contract.key())
        if hit is not None:
            return hit
        if self.disk_dir:
            path = Path(self.disk_dir) / f"{contract.key()}.json"
            if path.exists():
                trace = _load_trace(path)
                if not self.lazy:
                    self.records[contract.key()] = trace
                return trace
        return None

    def put(self, contract: CaptureContract, trace: Trace) -> Trace:
        stored = trace
        if self.sites:
            stored = Trace(prompt=trace.prompt, logits=trace.logits, meta=dict(trace.meta))
            for key, state in trace.states.items():
                if key in self.sites or state.ref.component in self.sites:
                    stored.add(state)
        if self.compress:
            stored = _compress_trace(stored)
        self.records[contract.key()] = stored
        if self.disk_dir:
            folder = Path(self.disk_dir)
            folder.mkdir(parents=True, exist_ok=True)
            _save_trace(folder / f"{contract.key()}.json", stored)
        return stored

    def clear(self) -> None:
        self.records.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": len(self.records),
            "keys": list(self.records),
            "disk_dir": self.disk_dir,
            "compress": self.compress,
            "lazy": self.lazy,
            "sites": None if self.sites is None else list(self.sites),
        }


def _save_trace(path: Path, trace: Trace) -> None:
    payload = {
        "prompt": trace.prompt,
        "logits": None if trace.logits is None else np.asarray(trace.logits).tolist(),
        "meta": trace.meta,
        "states": [
            {"ref": state.ref.to_dict(), "value": state.value.tolist(), "kind": state.kind}
            for state in trace
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _load_trace(path: Path) -> Trace:
    payload = json.loads(path.read_text(encoding="utf-8"))
    trace = Trace(
        prompt=payload["prompt"],
        logits=None if payload["logits"] is None else np.asarray(payload["logits"], dtype=np.float64),
        meta=dict(payload.get("meta") or {}),
    )
    for row in payload["states"]:
        ref = NodeRef.parse(row["ref"]["key"])
        trace.add(State(ref, np.asarray(row["value"], dtype=np.float64), kind=row.get("kind", "activation")))
    return trace

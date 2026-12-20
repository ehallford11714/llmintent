"""TraceStore: memory plus disk-backed arrays and a feature table."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mechcore.core.trace import Trace


@dataclass
class TraceStore:
    root: str | None = None
    memory: dict[str, Trace] = field(default_factory=dict)

    def put(self, key: str, trace: Trace) -> Trace:
        self.memory[key] = trace
        if self.root:
            folder = Path(self.root)
            folder.mkdir(parents=True, exist_ok=True)
            payload = {
                "prompt": trace.prompt,
                "logits": None if trace.logits is None else np.asarray(trace.logits).tolist(),
                "sites": {name: state.value.tolist() for name, state in trace.states.items()},
            }
            (folder / f"{key}.json").write_text(json.dumps(payload), encoding="utf-8")
            if trace.logits is not None:
                np.save(folder / f"{key}.logits.npy", np.asarray(trace.logits))
        return trace

    def get(self, key: str) -> Trace | None:
        if key in self.memory:
            return self.memory[key]
        if not self.root:
            return None
        path = Path(self.root) / f"{key}.json"
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        trace = Trace(prompt=payload["prompt"], logits=None if payload["logits"] is None else np.asarray(payload["logits"]))
        return trace

    def to_feature_frame(self) -> list[dict[str, Any]]:
        rows = []
        for key, trace in self.memory.items():
            row: dict[str, Any] = {"trace": key, "prompt": trace.prompt}
            if trace.logits is not None:
                logits = np.asarray(trace.logits).reshape(-1)
                row["logit_max"] = float(logits.max())
                row["logit_argmax"] = int(logits.argmax())
            for name, state in trace.states.items():
                row[f"{name}.norm"] = float(np.linalg.norm(state.value))
            rows.append(row)
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {"n": len(self.memory), "root": self.root, "keys": list(self.memory)}

"""TraceStore: memory plus disk-backed arrays and a feature table."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from mechcore.core.node import NodeRef
from mechcore.core.state import State
from mechcore.core.trace import Trace


def _snapshot(root: str, key: str) -> Path:
    if not key or "/" in key or "\\" in key or ":" in key or key in {".", ".."}:
        raise ValueError("disk trace keys must be single file names")
    return Path(root) / f"{key}.npz"


def _save(path: Path, trace: Trace) -> None:
    # Keep tensors out of JSON. A single atomic replacement also prevents
    # a reader from pairing new metadata with an older activation array.
    arrays = {}
    sites = []
    for idx, (name, state) in enumerate(trace.states.items()):
        arrays[f"site_{idx}"] = state.value
        sites.append(
            {
                "name": name,
                "ref": asdict(state.ref),
                "kind": state.kind,
                "meta": state.meta,
            }
        )
    if trace.logits is not None:
        arrays["logits"] = np.asarray(trace.logits)
    if any(array.dtype.hasobject for array in arrays.values()):
        raise TypeError("object arrays cannot be stored in a trace")
    manifest = json.dumps(
        {
            "prompt": trace.prompt,
            "tokens": trace.tokens,
            "meta": trace.meta,
            "sites": sites,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "trace.npz"
        np.savez(temp, manifest=manifest, **arrays)
        temp.replace(path)


def _load(path: Path) -> Trace:
    with np.load(path, allow_pickle=False) as arrays:
        manifest = json.loads(arrays["manifest"].item())
        trace = Trace(
            prompt=manifest["prompt"],
            logits=arrays.get("logits"),
            tokens=manifest["tokens"],
            meta=manifest["meta"],
        )
        for idx, site in enumerate(manifest["sites"]):
            trace.states[site["name"]] = State(
                NodeRef(**site["ref"]),
                arrays[f"site_{idx}"],
                kind=site["kind"],
                meta=site["meta"],
            )
    return trace


def _load_legacy(path: Path) -> Trace:
    payload = json.loads(path.read_text(encoding="utf-8"))
    logits = None if payload["logits"] is None else np.asarray(payload["logits"])
    trace = Trace(prompt=payload["prompt"], logits=logits)
    for name, value in payload.get("sites", {}).items():
        trace.states[name] = State(NodeRef.parse(name), np.asarray(value))
    return trace


@dataclass
class TraceStore:
    """Store numerical arrays and JSON-compatible metadata in one file per trace.

    Loading from disk also registers the trace for feature extraction. Older
    JSON snapshots are readable when no NPZ snapshot exists for the same key.
    """

    root: str | None = None
    memory: dict[str, Trace] = field(default_factory=dict)

    def put(self, key: str, trace: Trace) -> Trace:
        if self.root:
            _save(_snapshot(self.root, key), trace)
        self.memory[key] = trace
        return trace

    def get(self, key: str) -> Trace | None:
        if key in self.memory:
            return self.memory[key]
        if not self.root:
            return None
        path = _snapshot(self.root, key)
        if path.exists():
            trace = _load(path)
        elif path.with_suffix(".json").exists():
            trace = _load_legacy(path.with_suffix(".json"))
        else:
            return None
        self.memory[key] = trace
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

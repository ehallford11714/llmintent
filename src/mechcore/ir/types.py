"""Universal Mechanistic Graph IR primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TensorRef:
    name: str
    shape: tuple[int, ...] | None = None
    dtype: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "shape": None if self.shape is None else list(self.shape), "dtype": self.dtype}


@dataclass
class Operation:
    name: str
    op: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    module: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "op": self.op,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "module": self.module,
            "meta": dict(self.meta),
        }


@dataclass
class GraphIR:
    operations: list[Operation] = field(default_factory=list)
    tensors: dict[str, TensorRef] = field(default_factory=dict)
    parameters: list[str] = field(default_factory=list)
    source: str = "unknown"
    fallback: str | None = None
    unsupported: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "fallback": self.fallback,
            "n_operations": len(self.operations),
            "operations": [op.to_dict() for op in self.operations],
            "tensors": {k: v.to_dict() for k, v in self.tensors.items()},
            "parameters": list(self.parameters),
            "unsupported": list(self.unsupported),
            "meta": dict(self.meta),
        }

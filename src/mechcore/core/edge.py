"""Dependency between computational components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    kind: str = "computational"
    weight: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    def key(self) -> str:
        return f"{self.source}->{self.target}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "kind": self.kind,
            "weight": self.weight,
            "meta": dict(self.meta),
        }

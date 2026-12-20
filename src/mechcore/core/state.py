"""Captured activation, weight, or internal representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mechcore.core.node import NodeRef


def as_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


@dataclass
class State:
    ref: NodeRef
    value: np.ndarray
    kind: str = "activation"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.value = as_array(self.value)

    def copy(self) -> State:
        return State(self.ref, self.value.copy(), kind=self.kind, meta=dict(self.meta))

    def select(self) -> np.ndarray:
        arr = self.value
        # A live backend can select a logical site on its model-specific axes
        # before export. The remaining dimensions may be batch and width.
        if self.meta.get("selected") is True:
            return arr
        if self.ref.token is not None and arr.ndim >= 2:
            arr = arr[..., self.ref.token, :] if arr.ndim >= 3 else arr[self.ref.token]
        if self.ref.index is not None and arr.ndim >= 1:
            arr = arr[..., self.ref.index]
        return np.asarray(arr, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref.to_dict(),
            "kind": self.kind,
            "shape": list(self.value.shape),
            "meta": dict(self.meta),
        }

"""Unified intervention engine.

Every method is a do-operation on a captured state or dependency:
activation patching, ablation, steering, projection, resampling, and edge patching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from mechcore.core.node import NodeRef
from mechcore.core.state import as_array

if TYPE_CHECKING:
    from torch import Tensor


def _operand(value: Any) -> np.ndarray | Tensor:
    # Delay detachment until the caller explicitly chooses the NumPy path.
    return value if hasattr(value, "detach") else as_array(value)


def _align(base: np.ndarray, source: np.ndarray | Tensor) -> np.ndarray:
    src = as_array(source)
    if src.shape == base.shape:
        return src
    if src.ndim == 1 and base.ndim >= 1 and src.shape[0] == base.shape[-1]:
        return np.broadcast_to(src, base.shape).copy()
    raise ValueError(f"cannot align source {src.shape} to target {base.shape}")


@dataclass
class Intervention:
    target: NodeRef
    kind: str = "custom"
    meta: dict[str, Any] = field(default_factory=dict)

    def apply(self, state: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target.to_dict(),
            "meta": dict(self.meta),
        }


@dataclass
class Patch(Intervention):
    source: np.ndarray | Tensor | None = None
    indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        self.kind = "patch"
        if self.source is not None:
            self.source = _operand(self.source)

    def apply(self, state: np.ndarray) -> np.ndarray:
        if self.source is None:
            raise ValueError("Patch requires a source state")
        out = as_array(state).copy()
        src = _align(out, self.source)
        if self.indices is None:
            return src
        idx = list(self.indices)
        out[..., idx] = src[..., idx]
        return out


@dataclass
class Ablate(Intervention):
    mode: str = "zero"
    indices: tuple[int, ...] | None = None
    baseline: np.ndarray | Tensor | None = None

    def __post_init__(self) -> None:
        self.kind = f"ablate_{self.mode}"
        if self.baseline is not None:
            self.baseline = _operand(self.baseline)

    def apply(self, state: np.ndarray) -> np.ndarray:
        out = as_array(state).copy()
        if self.indices is None:
            if self.mode == "zero":
                return np.zeros_like(out)
            if self.mode == "mean":
                fill = float(
                    np.mean(
                        as_array(self.baseline) if self.baseline is not None else out
                    )
                )
                return np.full_like(out, fill)
            raise ValueError(f"unknown ablation mode: {self.mode}")
        idx = list(self.indices)
        if self.mode == "zero":
            out[..., idx] = 0.0
        elif self.mode == "mean":
            base = self.baseline if self.baseline is not None else out
            out[..., idx] = np.mean(as_array(base)[..., idx], axis=0)
        else:
            raise ValueError(f"unknown ablation mode: {self.mode}")
        return out


@dataclass
class Steer(Intervention):
    direction: np.ndarray | Tensor | None = None
    coefficient: float = 1.0

    def __post_init__(self) -> None:
        self.kind = "steer"
        if self.direction is not None:
            self.direction = _operand(self.direction).reshape(-1)

    def apply(self, state: np.ndarray) -> np.ndarray:
        if self.direction is None:
            raise ValueError("Steer requires a direction")
        out = as_array(state).copy()
        vec = as_array(self.direction)
        if out.shape[-1] != vec.shape[0]:
            raise ValueError("steering direction width must match the last axis")
        out += float(self.coefficient) * vec
        return out


@dataclass
class Project(Intervention):
    basis: np.ndarray | Tensor | None = None
    erase: bool = True

    def __post_init__(self) -> None:
        self.kind = "project_out" if self.erase else "project_onto"
        if self.basis is not None:
            B = _operand(self.basis)
            self.basis = B.reshape(-1, 1) if B.ndim == 1 else B

    def apply(self, state: np.ndarray) -> np.ndarray:
        if self.basis is None:
            raise ValueError("Project requires a basis")
        out = as_array(state).copy()
        flat = out.reshape(-1, out.shape[-1])
        basis = as_array(self.basis)
        # Reduced QR can add spurious directions for dependent columns.
        proj = (flat @ basis) @ np.linalg.pinv(basis)
        restored = (flat - proj) if self.erase else proj
        return restored.reshape(out.shape)


@dataclass
class Resample(Intervention):
    donors: np.ndarray | Tensor | None = None
    keep: tuple[int, ...] | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        self.kind = "resample"
        if self.donors is not None:
            self.donors = _operand(self.donors)

    def apply(self, state: np.ndarray) -> np.ndarray:
        out = as_array(state).copy()
        if self.donors is None:
            raise ValueError("Resample requires donor rows")
        donors = as_array(self.donors)
        rng = np.random.default_rng(self.seed)
        if out.ndim == 1:
            pick = donors[int(rng.integers(0, len(donors)))]
            if self.keep is None:
                return pick.copy()
            mixed = pick.copy()
            mixed[list(self.keep)] = out[list(self.keep)]
            return mixed
        rows = out.reshape(-1, out.shape[-1])
        pick = donors[rng.integers(0, len(donors), size=len(rows))]
        if self.keep is not None:
            pick[:, list(self.keep)] = rows[:, list(self.keep)]
        return pick.reshape(out.shape)


@dataclass
class EdgePatch(Intervention):
    source_key: str = ""
    source: np.ndarray | Tensor | None = None

    def __post_init__(self) -> None:
        self.kind = "edge_patch"
        if self.source is not None:
            self.source = _operand(self.source)

    def apply(self, state: np.ndarray) -> np.ndarray:
        if self.source is None:
            raise ValueError("EdgePatch requires a source state")
        return _align(as_array(state), self.source)


def apply_intervention(state: np.ndarray, intervention: Intervention) -> np.ndarray:
    return intervention.apply(state)

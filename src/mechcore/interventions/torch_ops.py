"""Differentiable, out-of-place edits for batch-first activation tensors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mechcore.core.node import NodeRef
from mechcore.interventions.ops import (
    Ablate,
    EdgePatch,
    Intervention,
    Patch,
    Project,
    Resample,
    Steer,
)

if TYPE_CHECKING:
    from torch import Tensor


def _selection(
    ref: NodeRef, activation: Tensor, token_axis: int | None, index_axis: int | None
) -> tuple[slice | int, ...]:
    key: list[slice | int] = [slice(None)] * activation.ndim
    for name, pos, axis in (
        ("token", ref.token, token_axis),
        ("index", ref.index, index_axis),
    ):
        if pos is None:
            continue
        if axis is None or not -activation.ndim <= axis < activation.ndim:
            raise ValueError(f"{ref.key()} has no {name} axis")
        if key[axis] != slice(None):
            raise ValueError("token and index selectors cannot share an axis")
        if isinstance(pos, bool) or not isinstance(pos, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        size = activation.shape[axis]
        if not -size <= pos < size:
            raise IndexError(
                f"{name} {pos} out of range for axis {axis} of size {size}"
            )
        key[axis] = int(pos) % size
    return tuple(key)


def select_torch(
    ref: NodeRef,
    activation: Tensor,
    *,
    token_axis: int | None = 1,
    index_axis: int | None = -1,
) -> Tensor:
    """Select a view, dropping exactly the integer-indexed axes."""
    return activation[_selection(ref, activation, token_axis, index_axis)]


def _tensor(value: Any, like: Tensor) -> Tensor:
    import torch

    if value is None:
        raise ValueError(
            "intervention is missing its required source, direction, basis or donors"
        )
    # Torch cannot wrap negative-stride NumPy views such as reversed donor pools.
    if isinstance(value, np.ndarray) and (
        not value.flags.writeable or min(value.strides, default=0) < 0
    ):
        value = value.copy()
    return torch.as_tensor(value, device=like.device, dtype=like.dtype)


def _features(indices: tuple[int, ...], width: int) -> list[int]:
    if any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in indices
    ):
        raise TypeError("feature indices must be integers")
    if any(not -width <= i < width for i in indices):
        raise IndexError(f"feature index out of range for width {width}")
    normalized = [int(i) % width for i in indices]
    if len(set(normalized)) != len(normalized):
        raise ValueError("duplicate feature indices would produce ambiguous gradients")
    return normalized


def apply_torch(
    op: Intervention,
    activation: Tensor,
    *,
    token_axis: int | None = 1,
    index_axis: int | None = -1,
) -> Tensor:
    """Apply one intervention, preserving the input's shape, device, dtype and graph.

    Pass the hook's actual axes. For [batch, token, head, d_head], use (1, 2).
    For attention patterns [batch, head, destination, source], use (2, 1).
    A Patch donor may match the whole activation, the selected slice, or its
    final feature dimension. Explicit `indices` always refer to the last axis.
    """
    import torch

    if isinstance(op, EdgePatch):
        raise NotImplementedError("EdgePatch requires path isolation across hooks")
    if not isinstance(activation, torch.Tensor) or not activation.ndim:
        raise TypeError("expected a non-scalar torch.Tensor activation")
    key = _selection(op.target, activation, token_axis, index_axis)
    # Preserve a selected last axis as width one, so channels cannot turn
    # into tokens or batch entries during steering and projection.
    slices = tuple(slice(i, i + 1) if isinstance(i, int) else i for i in key)
    selected = activation[slices]
    channel = key[-1]
    indices = getattr(op, "indices", None)
    if indices is not None and isinstance(channel, int):
        raise ValueError(
            "choose either target.index or indices on the same feature axis"
        )

    def align(value: Any) -> Tensor:
        source = _tensor(value, activation)
        if source.shape == activation.shape:
            return source[slices]
        if source.shape in (activation[key].shape, selected.shape):
            return source.reshape(selected.shape)
        if source.ndim == 1:
            if source.shape[-1] == activation.shape[-1]:
                source = source[slices[-1]]
            if source.shape[-1] == selected.shape[-1]:
                return source.expand_as(selected)
        raise ValueError(
            f"cannot align source {tuple(source.shape)} to target {tuple(selected.shape)}"
        )

    if isinstance(op, Patch):
        replacement = align(op.source)
    elif isinstance(op, Ablate):
        if op.mode == "zero":
            replacement = torch.zeros_like(selected)
        elif op.mode == "mean":
            base = selected if op.baseline is None else align(op.baseline)
            mean = base.mean() if indices is None else base.mean(dim=0, keepdim=True)
            replacement = mean.expand_as(selected)
        else:
            raise ValueError(f"unknown ablation mode: {op.mode}")
    elif isinstance(op, Steer):
        direction = _tensor(op.direction, activation)
        # A direction is always a feature vector, including when batch == width.
        if direction.shape[-1] == activation.shape[-1]:
            direction = direction[slices[-1]]
        if direction.shape[-1] != selected.shape[-1]:
            raise ValueError("steering direction width must match the last axis")
        replacement = selected + float(op.coefficient) * direction
    elif isinstance(op, Project):
        basis = _tensor(op.basis, activation)
        if (
            basis.ndim != 2
            or basis.shape[0] != selected.shape[-1]
            or not basis.shape[1]
        ):
            raise ValueError("expected a [width, n_vectors] projection basis")
        # pinv projects onto the actual span even when the basis is rank-deficient.
        dtype = torch.float64 if activation.dtype == torch.float64 else torch.float32
        basis = basis.to(dtype)
        projection = (selected.to(dtype) @ basis) @ torch.linalg.pinv(basis)
        replacement = (selected - projection if op.erase else projection).to(
            activation.dtype
        )
    elif isinstance(op, Resample):
        donors = _tensor(op.donors, activation)
        if (
            donors.ndim != 2
            or donors.shape[0] == 0
            or donors.shape[1] != selected.shape[-1]
        ):
            raise ValueError("expected non-empty [n_donors, width] donor rows")
        # Match NumPy's seeded draws across devices without moving the activations.
        picks = np.random.default_rng(op.seed).integers(
            len(donors), size=selected.shape[:-1]
        )
        replacement = donors[torch.as_tensor(picks, device=activation.device)]
        if op.keep is not None:
            keep = _features(op.keep, selected.shape[-1])
            replacement[..., keep] = selected[..., keep]
    else:
        raise TypeError(f"unsupported torch intervention: {type(op).__name__}")

    out = activation.clone()
    if indices is None:
        out[slices] = replacement
    else:
        features = _features(indices, selected.shape[-1])
        out[slices][..., features] = replacement[..., features]
    return out

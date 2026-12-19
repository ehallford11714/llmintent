"""PyTorch hook helpers shared by capture and intervention."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch


def _as_hidden(out: Any) -> tuple[torch.Tensor, bool]:
    if isinstance(out, tuple):
        return out[0], True
    return out, False


def _restore(hidden: torch.Tensor, out: Any, packed: bool) -> Any:
    if packed:
        return (hidden,) + out[1:]
    return hidden


@contextmanager
def capture_hooks(modules: list[Any], store: dict[int, torch.Tensor]) -> Iterator[None]:
    handles = []

    def _make(idx: int):
        def hook(_module, _inp, out):
            hidden, _ = _as_hidden(out)
            store[idx] = hidden.detach()
            return out

        return hook

    try:
        for i, module in enumerate(modules):
            handles.append(module.register_forward_hook(_make(i)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def intervene_hooks(
    modules: list[Any],
    writers: dict[int, Callable[[torch.Tensor], torch.Tensor]],
) -> Iterator[None]:
    handles = []

    def _make(idx: int):
        def hook(_module, _inp, out):
            hidden, packed = _as_hidden(out)
            if idx not in writers:
                return out
            updated = writers[idx](hidden.clone())
            return _restore(updated, out, packed)

        return hook

    try:
        for i, module in enumerate(modules):
            if i in writers:
                handles.append(module.register_forward_hook(_make(i)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def add_direction(hidden: torch.Tensor, direction: torch.Tensor, coefficient: float, token: int = -1) -> torch.Tensor:
    out = hidden.clone()
    vec = direction.to(device=out.device, dtype=out.dtype)
    out[:, token, :] = out[:, token, :] + float(coefficient) * vec
    return out

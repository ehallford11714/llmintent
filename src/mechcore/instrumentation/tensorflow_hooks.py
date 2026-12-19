"""TensorFlow / Keras call hooks for capture and intervention."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy(), dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


@contextmanager
def keras_capture(layers: list[Any], store: dict[int, np.ndarray]) -> Iterator[None]:
    originals = []

    def _wrap(idx: int, layer: Any):
        original = layer.call

        def call(inputs, *args, **kwargs):
            out = original(inputs, *args, **kwargs)
            store[idx] = _to_numpy(out)
            return out

        return original, call

    try:
        for i, layer in enumerate(layers):
            original, call = _wrap(i, layer)
            originals.append((layer, original))
            layer.call = call
        yield
    finally:
        for layer, original in originals:
            layer.call = original


@contextmanager
def keras_intervene(layers: list[Any], writers: dict[int, Callable[[np.ndarray], np.ndarray]]) -> Iterator[None]:
    originals = []

    def _wrap(idx: int, layer: Any):
        original = layer.call

        def call(inputs, *args, **kwargs):
            out = original(inputs, *args, **kwargs)
            if idx not in writers:
                return out
            updated = writers[idx](_to_numpy(out))
            try:
                import tensorflow as tf

                return tf.convert_to_tensor(updated, dtype=out.dtype)
            except Exception:
                return updated

        return original, call

    try:
        for i, layer in enumerate(layers):
            if i in writers:
                original, call = _wrap(i, layer)
                originals.append((layer, original))
                layer.call = call
        yield
    finally:
        for layer, original in originals:
            layer.call = original

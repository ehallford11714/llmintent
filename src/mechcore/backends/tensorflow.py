"""TensorFlow / Keras instrumentation. Import stays lazy so the core package does not require TF."""

from __future__ import annotations

from typing import Any

import numpy as np

from mechcore.core.node import NodeRef
from mechcore.core.state import State
from mechcore.core.trace import Trace
from mechcore.instrumentation.identify import identify_tensorflow
from mechcore.instrumentation.tensorflow_hooks import keras_capture, keras_intervene
from mechcore.interventions.ops import Intervention


def tensorflow_available() -> bool:
    try:
        import tensorflow  # noqa: F401

        return True
    except Exception:
        return False


class TensorflowBackend:
    def __init__(self, model: Any, *, model_id: str = "tensorflow"):
        if not hasattr(model, "layers"):
            raise TypeError("TensorflowBackend expects a Keras model with .layers")
        self.model = model
        self.layers = list(model.layers)
        self.model_id = model_id

    def identify(self) -> dict[str, Any]:
        return {"backend": "tensorflow", "sites": identify_tensorflow(self.model)}

    def trace(self, inputs: Any, *, prompt: str = "") -> Trace:
        store: dict[int, np.ndarray] = {}
        with keras_capture(self.layers, store):
            out = self.model(inputs, training=False) if callable(self.model) else self.model.predict(inputs)
        trace = Trace(prompt=prompt, meta={"backend": "tensorflow", "model_id": self.model_id})
        arr = np.asarray(out.numpy() if hasattr(out, "numpy") else out, dtype=np.float64)
        trace.logits = arr
        for idx, hidden in store.items():
            ref = NodeRef(layer=idx, component="custom", tensor="output", path=getattr(self.layers[idx], "name", str(idx)))
            trace.add(State(ref, hidden))
        return trace

    def intervene(self, inputs: Any, interventions: list[Intervention], *, prompt: str = "") -> Trace:
        writers = {}
        for item in interventions:
            layer = 0 if item.target.layer is None else int(item.target.layer)
            writers[layer] = lambda hidden, op=item: op.apply(hidden)
        store: dict[int, np.ndarray] = {}
        with keras_intervene(self.layers, writers), keras_capture(self.layers, store):
            out = self.model(inputs, training=False) if callable(self.model) else self.model.predict(inputs)
        trace = Trace(prompt=prompt, meta={"backend": "tensorflow", "intervened": True})
        trace.logits = np.asarray(out.numpy() if hasattr(out, "numpy") else out, dtype=np.float64)
        for idx, hidden in store.items():
            ref = NodeRef(layer=idx, component="custom", tensor="output", path=getattr(self.layers[idx], "name", str(idx)))
            trace.add(State(ref, hidden))
        return trace

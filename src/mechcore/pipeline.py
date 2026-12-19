"""Identify, anchor, hook, capture, and intervene as one pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from mechcore.backends.base import backend_status
from mechcore.backends.pytorch import TorchBackend
from mechcore.backends.tensorflow import TensorflowBackend, tensorflow_available
from mechcore.core.node import NodeRef
from mechcore.instrumentation.identify import identify_model
from mechcore.interventions.ops import Ablate, Steer
from mechcore.runtime.parity import numerical_parity


class TinyTorch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 3)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.layers[0](x))
        return self.layers[1](h)


def _tiny_tensorflow():
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(4, activation="tanh", input_shape=(4,), name="dense_0"),
            tf.keras.layers.Dense(3, name="dense_1"),
        ]
    )
    return model


def run_hook_pipeline(*, backend: str = "pytorch", seed: int = 0) -> dict[str, Any]:
    backend = backend.lower()
    status = {row["name"]: row for row in backend_status()}
    if backend == "tensorflow":
        if not tensorflow_available():
            return {
                "schema": "mechcore.pipeline/v1",
                "backend": "tensorflow",
                "available": False,
                "passed": False,
                "reason": "tensorflow is not installed",
                "backends": backend_status(),
            }
        model = _tiny_tensorflow()
        ident = identify_model(model, backend="tensorflow")
        engine = TensorflowBackend(model, model_id="tiny-tf")
        inputs = np.random.default_rng(seed).normal(size=(2, 4)).astype("float32")
        native = np.asarray(model(inputs, training=False))
        clean = engine.trace(inputs, prompt="tf-pipeline")
        node = NodeRef(layer=0, component="mlp", tensor="output", path="dense_0")
        dirty = engine.intervene(inputs, [Ablate(target=node, mode="zero")], prompt="tf-pipeline")
        parity = numerical_parity(native, clean.logits, atol=1e-5, rtol=1e-4)
        moved = float(np.linalg.norm(dirty.logits - clean.logits)) > 1e-6
        return {
            "schema": "mechcore.pipeline/v1",
            "backend": "tensorflow",
            "available": True,
            "passed": bool(ident["n_sites"] >= 2 and parity["parity"] and moved),
            "identify": ident,
            "parity": parity,
            "intervened": moved,
            "anchors": ident["anchors"],
        }

    torch.manual_seed(seed)
    model = TinyTorch()
    ident = identify_model(model, backend="pytorch")
    layers = list(model.layers)
    engine = TorchBackend(model, layers, model_id="tiny-torch")
    inputs = torch.randn(2, 4)
    with torch.no_grad():
        native = model(inputs).detach().cpu().numpy()
    clean = engine.trace(inputs, prompt="torch-pipeline")
    node = NodeRef(layer=0, component="residual", tensor="post")
    dirty = engine.intervene(
        inputs,
        [Steer(target=node, direction=np.ones(4), coefficient=0.5)],
        prompt="torch-pipeline",
    )
    parity = numerical_parity(native, clean.logits)
    moved = float(np.linalg.norm(dirty.logits - clean.logits)) > 1e-6
    identified = engine.identify()
    return {
        "schema": "mechcore.pipeline/v1",
        "backend": "pytorch",
        "available": True,
        "passed": bool(ident["n_sites"] >= 2 and parity["parity"] and moved),
        "identify": ident,
        "engine_identify": identified,
        "parity": parity,
        "intervened": moved,
        "anchors": ident["anchors"],
        "tensorflow": status.get("tensorflow"),
    }


def run_backend_pipelines(seed: int = 0) -> dict[str, Any]:
    torch_report = run_hook_pipeline(backend="pytorch", seed=seed)
    tf_report = run_hook_pipeline(backend="tensorflow", seed=seed)
    return {
        "schema": "mechcore.pipeline.suite/v1",
        "passed": bool(torch_report["passed"] and (tf_report["passed"] or not tf_report.get("available", True))),
        "pytorch": torch_report,
        "tensorflow": tf_report,
        "notes": [
            "Each hook site is anchored with a NodeRef key.",
            "Unmodified hooked execution must match native outputs.",
            "TensorFlow stays labeled unavailable unless the package is installed.",
        ],
    }

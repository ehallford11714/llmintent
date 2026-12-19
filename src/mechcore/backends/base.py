"""Backend capability report. Missing optional stacks stay labeled unavailable."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from typing import Any


@dataclass
class BackendStatus:
    name: str
    available: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "available": self.available, "reason": self.reason}


def backend_status() -> list[dict[str, Any]]:
    rows = [
        BackendStatus("pytorch", find_spec("torch") is not None, "core tensor backend"),
        BackendStatus("huggingface", find_spec("transformers") is not None, "HF adapter"),
        BackendStatus(
            "transformerlens",
            find_spec("transformer_lens") is not None,
            "optional TransformerLens adapter",
        ),
        BackendStatus("nnsight", find_spec("nnsight") is not None, "optional NNsight adapter"),
        BackendStatus("jax", find_spec("jax") is not None, "optional JAX adapter"),
        BackendStatus(
            "tensorflow",
            find_spec("tensorflow") is not None,
            "optional TensorFlow / Keras hook adapter",
        ),
    ]
    return [row.to_dict() for row in rows]

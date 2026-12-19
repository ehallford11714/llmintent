"""Hugging Face adapter. Reuses a loaded module list; it does not download weights."""

from __future__ import annotations

from typing import Any

from mechcore.backends.pytorch import TorchBackend


def locate_layers(model: Any) -> list[Any]:
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "layers"):
        return list(model.layers)
    raise AttributeError("cannot locate transformer layers")


class HuggingFaceBackend(TorchBackend):
    def __init__(self, model: Any, *, model_id: str = "hf"):
        super().__init__(model, locate_layers(model), model_id=model_id)

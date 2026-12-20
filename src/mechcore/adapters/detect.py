"""Detect an architecture adapter from module structure."""

from __future__ import annotations

from typing import Any

from mechcore.adapters.base import ArchitectureAdapter
from mechcore.adapters.transformer import (
    CNNAdapter,
    GPT2Adapter,
    GenericTransformerAdapter,
    KerasAdapter,
    LlamaLikeAdapter,
    RNNAdapter,
)


def detect_adapter(model: Any) -> ArchitectureAdapter:
    name = type(model).__name__.lower()
    module = type(model).__module__.lower()
    if hasattr(model, "layers") and "keras" in module:
        return KerasAdapter(model)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return GPT2Adapter(model)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return LlamaLikeAdapter(model)
    if "lstm" in name or "rnn" in name or "gru" in name:
        return RNNAdapter(model)
    if "conv" in name or hasattr(model, "features"):
        return CNNAdapter(model)
    if hasattr(model, "named_modules"):
        return GenericTransformerAdapter(model)
    return GenericTransformerAdapter(model)

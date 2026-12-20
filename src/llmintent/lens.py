"""Use TransformerLens with an LLMIntent checkpoint or a loaded HF bundle."""

from __future__ import annotations

from typing import Any

from llmintent.lens_experiment import paired_patch_experiment
from llmintent.models import ModelBundle
from mechcore import Ablate, Model, NodeRef, Patch, Project, Resample, Steer
from mechcore.backends.transformerlens import (
    TransformerLensBackend,
    TransformerLensTrace,
)

__all__ = [
    "Ablate",
    "Model",
    "NodeRef",
    "Patch",
    "Project",
    "Resample",
    "Steer",
    "TransformerLensBackend",
    "TransformerLensTrace",
    "lens_from_bundle",
    "paired_patch_experiment",
]


def lens_from_bundle(bundle: ModelBundle, **kwargs: Any) -> TransformerLensBackend:
    """Instrument the supplied HF model *in place* and put it in evaluation mode.

    Reuse the returned bridge across experiments. Keep a separate unmodified
    model if comparing against raw HF. A GGUF weights-only bundle cannot run.
    """
    if bundle.weights_only or bundle.model is None or bundle.tokenizer is None:
        raise ValueError("Live tracing requires a runnable HF model and its tokenizer")
    if "device_map" not in kwargs and not getattr(bundle.model, "hf_device_map", None):
        kwargs.setdefault("device", bundle.device)
    return Model.from_pretrained(
        bundle.name, hf_model=bundle.model, tokenizer=bundle.tokenizer, **kwargs
    )

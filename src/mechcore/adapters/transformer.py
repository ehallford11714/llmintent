"""Architecture-native adapters. Unsupported sites are reported, not approximated."""

from __future__ import annotations

from typing import Any

import numpy as np

from mechcore.adapters.base import ArchitectureAdapter
from mechcore.backends.pytorch import TorchBackend
from mechcore.backends.tensorflow import TensorflowBackend
from mechcore.instrumentation.identify import identify_model
from mechcore.interventions.ops import Ablate


def _layers(model: Any) -> list[Any]:
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "layers"):
        return list(model.layers)
    return [module for name, module in model.named_modules() if name and not list(module.children())]


class GenericTransformerAdapter(ArchitectureAdapter):
    name = "generic_transformer"

    def discover_nodes(self) -> list[dict[str, Any]]:
        return identify_model(self.model, backend="pytorch")["sites"]

    def capture(self, inputs: Any, nodes: list[str] | None = None) -> dict[str, Any]:
        backend = TorchBackend(self.model, _layers(self.model), model_id=self.name)
        trace = backend.trace(inputs)
        return {"logits": None if trace.logits is None else trace.logits.tolist(), "sites": list(trace.states), "nodes": nodes}

    def intervene(self, inputs: Any, interventions: list[Any]) -> dict[str, Any]:
        backend = TorchBackend(self.model, _layers(self.model), model_id=self.name)
        trace = backend.intervene(inputs, interventions)
        return {"logits": None if trace.logits is None else trace.logits.tolist()}

    def capabilities(self) -> dict[str, Any]:
        return {
            "architecture": self.name,
            "hooks": True,
            "attention_qkv": False,
            "unsupported": ["qkv", "rope", "kv_cache"],
        }


class GPT2Adapter(GenericTransformerAdapter):
    name = "gpt2"

    def discover_nodes(self) -> list[dict[str, Any]]:
        sites = super().discover_nodes()
        for i, block in enumerate(_layers(self.model)):
            attn = getattr(block, "attn", None)
            if attn is None:
                continue
            for tensor in ("q", "k", "v", "pattern", "head_output"):
                sites.append(
                    {
                        "anchor": f"L{i}/attention/-/I*/{tensor}/T*",
                        "backend": "pytorch",
                        "module": f"transformer.h.{i}.attn",
                        "kind": type(attn).__name__,
                        "hooks": ["forward"],
                        "available": tensor == "head_output",
                    }
                )
        return sites

    def capabilities(self) -> dict[str, Any]:
        return {
            "architecture": "gpt2",
            "hooks": True,
            "attention_qkv": False,
            "unsupported": ["fused_qkv_split", "kv_cache_write"],
            "reference_path": "module hooks on residual blocks; fused QKV is not split unless a reference path is selected",
        }


class LlamaLikeAdapter(GenericTransformerAdapter):
    name = "llama_like"

    def capabilities(self) -> dict[str, Any]:
        return {
            "architecture": self.name,
            "hooks": True,
            "attention_qkv": False,
            "unsupported": ["gqa_head_map", "rope_trace", "rms_norm_write"],
        }


class KerasAdapter(ArchitectureAdapter):
    name = "keras"

    def discover_nodes(self) -> list[dict[str, Any]]:
        return identify_model(self.model, backend="tensorflow")["sites"]

    def capture(self, inputs: Any, nodes: list[str] | None = None) -> dict[str, Any]:
        trace = TensorflowBackend(self.model).trace(inputs)
        return {"logits": None if trace.logits is None else np.asarray(trace.logits).tolist(), "sites": list(trace.states)}

    def intervene(self, inputs: Any, interventions: list[Any]) -> dict[str, Any]:
        trace = TensorflowBackend(self.model).intervene(inputs, interventions or [Ablate(target=__import__("mechcore").NodeRef(layer=0), mode="zero")])
        return {"logits": None if trace.logits is None else np.asarray(trace.logits).tolist()}

    def capabilities(self) -> dict[str, Any]:
        return {"architecture": "keras", "hooks": True, "attention_qkv": False, "unsupported": ["tf_function_graph_rewrite"]}


class RNNAdapter(GenericTransformerAdapter):
    name = "rnn"

    def capabilities(self) -> dict[str, Any]:
        return {"architecture": "rnn", "hooks": True, "unsupported": ["gate_decomposition"]}


class CNNAdapter(GenericTransformerAdapter):
    name = "cnn"

    def capabilities(self) -> dict[str, Any]:
        return {"architecture": "cnn", "hooks": True, "unsupported": ["receptive_field_map"]}

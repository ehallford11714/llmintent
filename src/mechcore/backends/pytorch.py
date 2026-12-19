"""PyTorch instrumentation for a module list."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from mechcore.core.node import NodeRef
from mechcore.core.state import State
from mechcore.core.trace import Trace
from mechcore.instrumentation.hooks import capture_hooks, intervene_hooks
from mechcore.instrumentation.identify import identify_pytorch
from mechcore.interventions.ops import Intervention


class TorchBackend:
    def __init__(self, model: Any, layers: list[Any], *, model_id: str = "torch"):
        self.model = model
        self.layers = layers
        self.model_id = model_id

    def identify(self) -> dict[str, Any]:
        named = identify_pytorch(self.model) if hasattr(self.model, "named_modules") else []
        if named:
            return {"backend": "pytorch", "sites": named}
        sites = []
        for i, module in enumerate(self.layers):
            ref = NodeRef(layer=i, component="residual", tensor="post")
            sites.append({"anchor": ref.key(), "backend": "pytorch", "module": type(module).__name__, "ref": ref.to_dict()})
        return {"backend": "pytorch", "sites": sites}

    def trace(self, inputs: torch.Tensor, *, prompt: str = "") -> Trace:
        store: dict[int, torch.Tensor] = {}
        self.model.eval()
        with torch.no_grad(), capture_hooks(self.layers, store):
            out = self.model(inputs)
        logits = out.logits if hasattr(out, "logits") else out
        trace = Trace(prompt=prompt, meta={"backend": "pytorch", "model_id": self.model_id})
        if isinstance(logits, torch.Tensor):
            trace.logits = logits.detach().float().cpu().numpy()
        for idx, hidden in store.items():
            ref = NodeRef(layer=idx, component="residual", tensor="post")
            trace.add(State(ref, hidden.float().cpu().numpy()))
        return trace

    def intervene(
        self,
        inputs: torch.Tensor,
        interventions: list[Intervention],
        *,
        prompt: str = "",
    ) -> Trace:
        writers = {}
        for item in interventions:
            layer = 0 if item.target.layer is None else int(item.target.layer)

            def _writer(hidden: torch.Tensor, op: Intervention = item) -> torch.Tensor:
                arr = op.apply(hidden.detach().float().cpu().numpy())
                return torch.as_tensor(arr, device=hidden.device, dtype=hidden.dtype)

            writers[layer] = _writer
        store: dict[int, torch.Tensor] = {}
        self.model.eval()
        with torch.no_grad(), intervene_hooks(self.layers, writers), capture_hooks(self.layers, store):
            out = self.model(inputs)
        logits = out.logits if hasattr(out, "logits") else out
        trace = Trace(prompt=prompt, meta={"backend": "pytorch", "intervened": True})
        if isinstance(logits, torch.Tensor):
            trace.logits = logits.detach().float().cpu().numpy()
        for idx, hidden in store.items():
            ref = NodeRef(layer=idx, component="residual", tensor="post")
            trace.add(State(ref, hidden.float().cpu().numpy()))
        return trace

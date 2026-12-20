"""Common architecture-adapter contract."""

from __future__ import annotations

from typing import Any

from mechcore.ir.extract import extract_ir
from mechcore.runtime.parity import numerical_parity


class ArchitectureAdapter:
    name = "generic"

    def __init__(self, model: Any):
        self.model = model

    def discover_nodes(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def extract_graph(self, inputs: Any | None = None) -> dict[str, Any]:
        return extract_ir(self.model, inputs).to_dict()

    def register_hooks(self, nodes: list[str] | None = None) -> dict[str, Any]:
        return {"registered": list(nodes or [row["anchor"] for row in self.discover_nodes()])}

    def capture(self, inputs: Any, nodes: list[str] | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def intervene(self, inputs: Any, interventions: list[Any]) -> dict[str, Any]:
        raise NotImplementedError

    def decompose(self, node: str) -> dict[str, Any]:
        return {"node": node, "supported": False, "reason": f"{self.name} has no decomposition for {node}"}

    def verify_parity(self, inputs: Any) -> dict[str, Any]:
        native = self._native(inputs)
        captured = self.capture(inputs)
        hooked = captured.get("logits")
        if hooked is None:
            return {"parity": False, "reason": "capture did not return logits"}
        return numerical_parity(native, hooked)

    def capabilities(self) -> dict[str, Any]:
        return {
            "architecture": self.name,
            "hooks": True,
            "attention_qkv": False,
            "unsupported": [],
        }

    def _native(self, inputs: Any) -> Any:
        out = self.model(inputs)
        return out.detach().cpu().numpy() if hasattr(out, "detach") else out

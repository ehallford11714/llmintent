"""Identify hookable sites and assign stable computational anchors."""

from __future__ import annotations

from typing import Any

from mechcore.core.node import NodeRef


def _kind(module: Any) -> str:
    return type(module).__name__


def identify_pytorch(model: Any) -> list[dict[str, Any]]:
    sites = []
    modules = list(model.named_modules()) if hasattr(model, "named_modules") else []
    layer_i = 0
    for name, module in modules:
        if name == "":
            continue
        children = list(module.children()) if hasattr(module, "children") else []
        if children:
            continue
        component = "mlp" if "linear" in _kind(module).lower() or "dense" in _kind(module).lower() else "custom"
        ref = NodeRef(layer=layer_i, component=component, tensor="output", path=name)
        sites.append(
            {
                "anchor": ref.key(),
                "backend": "pytorch",
                "module": name,
                "kind": _kind(module),
                "hooks": ["forward_pre", "forward"],
                "ref": ref.to_dict(),
            }
        )
        layer_i += 1
    return sites


def identify_tensorflow(model: Any) -> list[dict[str, Any]]:
    sites = []
    layers = list(getattr(model, "layers", []) or [])
    for i, layer in enumerate(layers):
        name = getattr(layer, "name", f"layer_{i}")
        kind = _kind(layer)
        component = "mlp" if "dense" in kind.lower() else "custom"
        ref = NodeRef(layer=i, component=component, tensor="output", path=name)
        sites.append(
            {
                "anchor": ref.key(),
                "backend": "tensorflow",
                "module": name,
                "kind": kind,
                "hooks": ["call"],
                "ref": ref.to_dict(),
            }
        )
    return sites


def identify_model(model: Any, *, backend: str | None = None) -> dict[str, Any]:
    name = (backend or "").lower()
    if not name:
        mod = type(model).__module__
        if mod.startswith("torch") or hasattr(model, "named_modules"):
            name = "pytorch"
        elif hasattr(model, "layers"):
            name = "tensorflow"
        else:
            name = "unknown"
    if name == "pytorch":
        sites = identify_pytorch(model)
    elif name == "tensorflow":
        sites = identify_tensorflow(model)
    else:
        sites = []
    return {
        "backend": name,
        "n_sites": len(sites),
        "sites": sites,
        "anchors": [row["anchor"] for row in sites],
    }

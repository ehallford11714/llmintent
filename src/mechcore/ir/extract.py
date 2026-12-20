"""Extract executed or module-order IR. Unsupported dynamic ops stay labeled."""

from __future__ import annotations

from typing import Any

from mechcore.ir.types import GraphIR, Operation, TensorRef


def extract_ir(model: Any, example_input: Any | None = None) -> GraphIR:
    if hasattr(model, "named_modules"):
        traced = _try_fx(model, example_input)
        if traced is not None:
            return traced
        exported = _try_export(model, example_input)
        if exported is not None:
            return exported
        return _module_ir(model, fallback="named_modules")
    if hasattr(model, "layers"):
        return _keras_ir(model)
    return GraphIR(source="unknown", fallback="empty", unsupported=["no named_modules or layers"])


def _try_fx(model: Any, example_input: Any | None) -> GraphIR | None:
    try:
        import torch.fx as fx

        traced = fx.symbolic_trace(model)
    except Exception as exc:  # noqa: BLE001
        return None if example_input is None else _module_ir(model, fallback=f"fx_failed:{type(exc).__name__}")
    ir = GraphIR(source="torch.fx")
    for node in traced.graph.nodes:
        inputs = tuple(str(arg) for arg in node.args if hasattr(arg, "op") or isinstance(arg, str))
        ir.operations.append(
            Operation(name=node.name, op=str(node.op), inputs=inputs, outputs=(node.name,), module=str(node.target))
        )
        ir.tensors[node.name] = TensorRef(node.name)
        if node.op == "get_attr":
            ir.parameters.append(str(node.target))
    ir.meta["n_nodes"] = len(ir.operations)
    return ir


def _try_export(model: Any, example_input: Any | None) -> GraphIR | None:
    if example_input is None:
        return None
    try:
        import torch

        exported = torch.export.export(model, (example_input,))
    except Exception:
        return None
    ir = GraphIR(source="torch.export")
    graph = getattr(exported, "graph", None)
    if graph is None:
        return None
    for node in graph.nodes:
        ir.operations.append(Operation(name=node.name, op=str(node.op), outputs=(node.name,), module=str(node.target)))
        ir.tensors[node.name] = TensorRef(node.name)
    return ir


def _module_ir(model: Any, *, fallback: str) -> GraphIR:
    ir = GraphIR(source="modules", fallback=fallback)
    prev = None
    for name, module in model.named_modules():
        if name == "":
            continue
        op = Operation(
            name=name.replace(".", "_"),
            op="call_module",
            inputs=() if prev is None else (prev,),
            outputs=(name,),
            module=type(module).__name__,
        )
        ir.operations.append(op)
        ir.tensors[name] = TensorRef(name)
        prev = name
    if hasattr(model, "named_parameters"):
        ir.parameters = [name for name, _ in model.named_parameters()]
    return ir


def _keras_ir(model: Any) -> GraphIR:
    ir = GraphIR(source="keras.layers")
    prev = None
    for layer in list(model.layers):
        name = getattr(layer, "name", type(layer).__name__)
        ir.operations.append(
            Operation(
                name=name,
                op="call_layer",
                inputs=() if prev is None else (prev,),
                outputs=(name,),
                module=type(layer).__name__,
            )
        )
        ir.tensors[name] = TensorRef(name)
        prev = name
    return ir

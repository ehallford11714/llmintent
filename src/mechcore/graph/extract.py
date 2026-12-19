"""Automatic computational-graph extraction."""

from __future__ import annotations

from typing import Any

from mechcore.core.edge import Edge
from mechcore.core.graph import ComputationalGraph, transformer_graph
from mechcore.core.node import Node, NodeRef
from mechcore.graph.multiscale import coarsen_graph
from mechcore.graph.registry import architecture_graph


def extract_graph(
    model: Any,
    *,
    granularity: str | int = "operation",
    include_weights: bool = True,
    include_dependencies: bool = True,
    include_gradients: bool = False,
) -> ComputationalGraph:
    if hasattr(model, "graph") and isinstance(getattr(model, "graph"), ComputationalGraph):
        graph = model.graph
    elif hasattr(model, "n_layers"):
        graph = transformer_graph(int(model.n_layers), n_heads=int(getattr(model, "n_heads", 4)))
    elif hasattr(model, "named_modules"):
        graph = _extract_torch(model)
    else:
        graph = architecture_graph(str(getattr(model, "architecture", "custom")))
    graph.meta["include_weights"] = bool(include_weights)
    graph.meta["include_dependencies"] = bool(include_dependencies)
    graph.meta["include_gradients"] = bool(include_gradients)
    if include_weights and hasattr(model, "weights"):
        graph.meta["n_weight_tensors"] = len(getattr(model, "weights"))
    if include_gradients:
        graph.meta["gradient_sites"] = [key for key in graph.nodes]
    if granularity not in {"operation", 5}:
        graph = coarsen_graph(graph, granularity=granularity)
    if not include_dependencies:
        graph.edges = []
    return graph


def _extract_torch(model: Any) -> ComputationalGraph:
    graph = ComputationalGraph(architecture="pytorch")
    prev = None
    for name, module in model.named_modules():
        if name == "":
            continue
        node = Node(NodeRef(component="custom", path=name, tensor=type(module).__name__), kind="module")
        graph.add_node(node)
        if prev is not None:
            graph.add_edge(Edge(prev, node.key, kind="module_order"))
        prev = node.key
    return graph

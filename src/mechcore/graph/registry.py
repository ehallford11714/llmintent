"""Architecture registry for addressable computational templates."""

from __future__ import annotations

from typing import Any

from mechcore.core.edge import Edge
from mechcore.core.graph import ComputationalGraph, transformer_graph
from mechcore.core.node import Node, NodeRef

ARCHITECTURES = (
    "transformer",
    "moe",
    "ssm",
    "rnn",
    "vit",
    "multimodal",
    "diffusion",
    "custom",
)


def list_architectures() -> list[str]:
    return list(ARCHITECTURES)


def _stack(architecture: str, n_layers: int, nodes_for_layer) -> ComputationalGraph:
    graph = ComputationalGraph(architecture=architecture, meta={"n_layers": n_layers})
    prev = Node(NodeRef(component="embed", tensor="output"), kind="embed")
    graph.add_node(prev)
    prev_key = prev.key
    for layer in range(n_layers):
        layer_nodes = nodes_for_layer(layer)
        for node in layer_nodes:
            graph.add_node(node)
            graph.add_edge(Edge(prev_key, node.key, kind="read"))
            prev_key = node.key
    out = Node(NodeRef(component="unembed", tensor="logits"), parents=(prev_key,), kind="unembed")
    graph.add_node(out)
    graph.add_edge(Edge(prev_key, out.key, kind="read"))
    return graph


def architecture_graph(architecture: str, *, n_layers: int = 2, n_heads: int = 4, n_experts: int = 4) -> ComputationalGraph:
    name = architecture.lower()
    if name == "transformer":
        return transformer_graph(n_layers, n_heads=n_heads)
    if name == "moe":
        def nodes(layer: int):
            rows = [
                Node(NodeRef(layer=layer, component="attention", subcomponent="head", tensor="output"), kind="attention"),
                Node(NodeRef(layer=layer, component="router", tensor="probs"), kind="router"),
            ]
            for expert in range(n_experts):
                rows.append(Node(NodeRef(layer=layer, component="expert", expert=expert, tensor="output"), kind="expert"))
            rows.append(Node(NodeRef(layer=layer, component="residual", tensor="post"), kind="residual"))
            return rows
        return _stack("moe", n_layers, nodes)
    if name == "ssm":
        return _stack(
            "ssm",
            n_layers,
            lambda layer: [
                Node(NodeRef(layer=layer, component="ssm", subcomponent="state", tensor="hidden"), kind="ssm"),
                Node(NodeRef(layer=layer, component="ssm", subcomponent="transition", tensor="output"), kind="ssm"),
            ],
        )
    if name == "rnn":
        return _stack(
            "rnn",
            n_layers,
            lambda layer: [
                Node(NodeRef(layer=layer, component="rnn", subcomponent="gate", tensor="forget"), kind="rnn"),
                Node(NodeRef(layer=layer, component="rnn", subcomponent="memory", tensor="cell"), kind="rnn"),
            ],
        )
    if name == "vit":
        return _stack(
            "vit",
            n_layers,
            lambda layer: [
                Node(NodeRef(layer=layer, component="patch", tensor="tokens"), kind="patch"),
                Node(NodeRef(layer=layer, component="attention", subcomponent="head", tensor="output"), kind="attention"),
            ],
        )
    if name == "multimodal":
        graph = transformer_graph(n_layers, n_heads=n_heads)
        graph.architecture = "multimodal"
        fusion = Node(NodeRef(component="fusion", modality="vision+text", tensor="output"), kind="fusion")
        graph.add_node(fusion)
        graph.add_edge(Edge(NodeRef(component="embed", tensor="output").key(), fusion.key, kind="fuse"))
        return graph
    if name == "diffusion":
        return _stack(
            "diffusion",
            n_layers,
            lambda layer: [
                Node(NodeRef(layer=layer, component="denoise", step=layer, tensor="state"), kind="denoise"),
                Node(NodeRef(layer=layer, component="attention", subcomponent="cross", tensor="output"), kind="attention"),
            ],
        )
    graph = ComputationalGraph(architecture="custom")
    graph.add_node(Node(NodeRef(component="custom", path="user.node"), kind="custom"))
    return graph


def registry_report() -> dict[str, Any]:
    return {
        name: {
            "n_nodes": len(architecture_graph(name).nodes),
            "n_edges": len(architecture_graph(name).edges),
        }
        for name in ARCHITECTURES
    }

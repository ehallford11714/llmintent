"""Computational graph G = (V, E)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mechcore.core.edge import Edge
from mechcore.core.node import Node, NodeRef


@dataclass
class ComputationalGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    architecture: str = "custom"
    meta: dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: Node) -> Node:
        self.nodes[node.key] = node
        return node

    def add_edge(self, edge: Edge) -> Edge:
        self.edges.append(edge)
        return edge

    def get(self, ref: NodeRef | str) -> Node:
        key = ref if isinstance(ref, str) else ref.key()
        if key in self.nodes:
            return self.nodes[key]
        if isinstance(ref, NodeRef):
            for node in self.nodes.values():
                if node.ref.matches(ref):
                    return node
        raise KeyError(f"graph has no node {key}")

    def parents(self, key: str) -> list[str]:
        return [e.source for e in self.edges if e.target == key]

    def children(self, key: str) -> list[str]:
        return [e.target for e in self.edges if e.source == key]

    def disable_edge(self, source: str, target: str) -> "ComputationalGraph":
        clone = ComputationalGraph(
            nodes=dict(self.nodes),
            edges=[e for e in self.edges if not (e.source == source and e.target == target)],
            architecture=self.architecture,
            meta=dict(self.meta),
        )
        clone.meta["disabled_edge"] = f"{source}->{target}"
        return clone

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
            "meta": dict(self.meta),
        }


def transformer_graph(n_layers: int, *, n_heads: int = 4) -> ComputationalGraph:
    """Residual/attention/MLP dependency graph for a decoder stack."""
    graph = ComputationalGraph(architecture="transformer", meta={"n_layers": n_layers, "n_heads": n_heads})
    embed = Node(NodeRef(component="embed", tensor="output"), kind="embed")
    graph.add_node(embed)
    prev = embed.key
    for layer in range(n_layers):
        attn = Node(
            NodeRef(layer=layer, component="attention", subcomponent="head", tensor="output"),
            parents=(prev,),
            kind="attention",
        )
        mlp = Node(NodeRef(layer=layer, component="mlp", tensor="output"), parents=(attn.key,), kind="mlp")
        resid = Node(
            NodeRef(layer=layer, component="residual", tensor="post"),
            parents=(prev, attn.key, mlp.key),
            kind="residual",
        )
        for node in (attn, mlp, resid):
            graph.add_node(node)
        graph.add_edge(Edge(prev, attn.key, kind="read"))
        graph.add_edge(Edge(attn.key, mlp.key, kind="write"))
        graph.add_edge(Edge(mlp.key, resid.key, kind="write"))
        graph.add_edge(Edge(prev, resid.key, kind="skip"))
        prev = resid.key
    unembed = Node(NodeRef(component="unembed", tensor="logits"), parents=(prev,), kind="unembed")
    graph.add_node(unembed)
    graph.add_edge(Edge(prev, unembed.key, kind="read"))
    return graph

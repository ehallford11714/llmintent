"""Move between graph resolutions without rebuilding the experiment."""

from __future__ import annotations

from mechcore.core.edge import Edge
from mechcore.core.graph import ComputationalGraph
from mechcore.core.node import Node, NodeRef

GRANULARITY = {
    0: "model",
    1: "layer",
    2: "block",
    3: "head",
    4: "feature",
    5: "operation",
}


def _bucket(node: Node, level: int) -> str:
    ref = node.ref
    if level <= 0:
        return "model"
    if level == 1:
        return f"L{ref.layer}" if ref.layer is not None else ref.component
    if level == 2:
        return f"L{ref.layer}/{ref.component}" if ref.layer is not None else ref.component
    if level == 3:
        extra = ref.subcomponent or ref.expert or ref.index
        return f"L{ref.layer}/{ref.component}/{extra}"
    if level == 4:
        return f"{ref.key()}/feature"
    return ref.key()


def coarsen_graph(graph: ComputationalGraph, *, granularity: int | str = 2) -> ComputationalGraph:
    if isinstance(granularity, str):
        inverse = {name: level for level, name in GRANULARITY.items()}
        aliases = {"operation": 5, "attention": 2, "mlp": 2, "layer": 1, "model": 0, "head": 3, "feature": 4}
        level = inverse.get(granularity, aliases.get(granularity, 2))
    else:
        level = int(granularity)
    coarse = ComputationalGraph(
        architecture=graph.architecture,
        meta={**graph.meta, "granularity": GRANULARITY.get(level, str(level)), "level": level},
    )
    mapping: dict[str, str] = {}
    for key, node in graph.nodes.items():
        bucket = _bucket(node, level)
        mapping[key] = bucket
        if bucket not in coarse.nodes:
            coarse.add_node(Node(NodeRef(component="custom", path=bucket), kind=GRANULARITY.get(level, "group")))
    seen = set()
    for edge in graph.edges:
        src, tgt = mapping[edge.source], mapping[edge.target]
        if src == tgt or (src, tgt) in seen:
            continue
        seen.add((src, tgt))
        coarse.add_edge(Edge(src, tgt, kind=edge.kind))
    return coarse

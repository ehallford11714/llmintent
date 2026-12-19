"""Registry of addressable nodes, including user-registered custom sites."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from mechcore.core.node import Node, NodeRef


@dataclass
class NodeRegistry:
    nodes: dict[str, Node] = field(default_factory=dict)
    resolvers: dict[str, Callable[[NodeRef], Any]] = field(default_factory=dict)

    def register(self, node: Node) -> Node:
        self.nodes[node.key] = node
        return node

    def register_custom(self, path: str, fn: Callable[..., Any] | None = None) -> Node:
        node = Node(NodeRef(component="custom", path=path), kind="custom", fn=fn)
        return self.register(node)

    def resolve(self, ref: NodeRef | str) -> Node:
        key = ref if isinstance(ref, str) else ref.key()
        if key in self.nodes:
            return self.nodes[key]
        if isinstance(ref, NodeRef):
            for node in self.nodes.values():
                if node.ref.matches(ref):
                    return node
        raise KeyError(f"unregistered node {key}")

    def keys(self) -> list[str]:
        return list(self.nodes)

"""Universal addressing for computational components."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, unquote

COMPONENTS = (
    "embed",
    "residual",
    "attention",
    "mlp",
    "unembed",
    "router",
    "expert",
    "ssm",
    "rnn",
    "patch",
    "fusion",
    "denoise",
    "custom",
)


@dataclass(frozen=True)
class NodeRef:
    """Architecture-agnostic address of one computational site."""

    layer: int | None = None
    component: str = "residual"
    subcomponent: str | None = None
    index: int | None = None
    tensor: str = "output"
    token: int | None = None
    expert: int | None = None
    step: int | None = None
    modality: str | None = None
    path: str | None = None

    def key(self) -> str:
        parts = [
            f"L{self.layer}" if self.layer is not None else "L*",
            self.component,
            self.subcomponent or "-",
            f"I{self.index}" if self.index is not None else "I*",
            self.tensor,
            f"T{self.token}" if self.token is not None else "T*",
        ]
        if self.expert is not None:
            parts.append(f"E{self.expert}")
        if self.step is not None:
            parts.append(f"S{self.step}")
        # Older keys appended bare strings for both modality and path. Keep
        # ordinary hook names unchanged, escaping only ambiguous suffixes.
        if self.component == "fusion" and self.modality == "vision+text":
            parts.append(self.modality)
        elif self.modality is not None:
            parts.append("M=" + quote(self.modality, safe=""))
        if self.path is not None:
            path = self.path
            if (
                path.startswith(("M=", "P="))
                or re.match(r"[ES]-?\d+(?:/|$)", path)
                or (
                    self.component == "fusion"
                    and path.split("/", 1)[0] == "vision+text"
                )
            ):
                path = "P=" + path
            parts.append(path)
        return "/".join(parts)

    def matches(self, other: NodeRef) -> bool:
        for field_name in (
            "layer",
            "component",
            "subcomponent",
            "index",
            "tensor",
            "token",
            "expert",
            "step",
            "modality",
            "path",
        ):
            left = getattr(self, field_name)
            right = getattr(other, field_name)
            if left is None or right is None:
                continue
            if left != right:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key(),
            "layer": self.layer,
            "component": self.component,
            "subcomponent": self.subcomponent,
            "index": self.index,
            "tensor": self.tensor,
            "token": self.token,
            "expert": self.expert,
            "step": self.step,
            "modality": self.modality,
            "path": self.path,
        }

    @classmethod
    def parse(cls, key: str) -> NodeRef:
        raw = str(key).strip()
        if "/" not in raw or not re.match(r"^(?:L(?:\*|-?\d+))?/", raw):
            return cls(path=raw, component="custom")
        parts = raw.split("/")
        layer = None if parts[0] in {"L*", ""} else int(parts[0][1:])
        component = parts[1] if len(parts) > 1 else "residual"
        sub = None if len(parts) < 3 or parts[2] == "-" else parts[2]
        index = None if len(parts) < 4 or parts[3] == "I*" else int(parts[3][1:])
        tensor = parts[4] if len(parts) > 4 else "output"
        token = None if len(parts) < 6 or parts[5] == "T*" else int(parts[5][1:])
        extra = parts[6:]
        expert = (
            int(extra.pop(0)[1:])
            if extra and re.fullmatch(r"E-?\d+", extra[0])
            else None
        )
        step = (
            int(extra.pop(0)[1:])
            if extra and re.fullmatch(r"S-?\d+", extra[0])
            else None
        )
        modality = None
        if extra and extra[0].startswith("M="):
            modality = unquote(extra.pop(0)[2:])
        elif extra and component == "fusion" and extra[0] == "vision+text":
            # Legacy architecture_graph("multimodal") used /vision+text.
            modality = extra.pop(0)
        path = "/".join(extra).removeprefix("P=") if extra else None
        return cls(
            layer=layer,
            component=component,
            subcomponent=sub,
            index=index,
            tensor=tensor,
            token=token,
            expert=expert,
            step=step,
            modality=modality,
            path=path,
        )


@dataclass
class Node:
    """Addressable computational component: h_v = f_v(parents; theta_v)."""

    ref: NodeRef
    parents: tuple[str, ...] = ()
    kind: str = "transform"
    meta: dict[str, Any] = field(default_factory=dict)
    fn: Callable[..., Any] | None = None

    @property
    def key(self) -> str:
        return self.ref.key()

    def compute(self, *inputs: Any, **kwargs: Any) -> Any:
        if self.fn is None:
            raise RuntimeError(f"node {self.key} has no compute function")
        return self.fn(*inputs, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref.to_dict(),
            "parents": list(self.parents),
            "kind": self.kind,
            "meta": dict(self.meta),
        }

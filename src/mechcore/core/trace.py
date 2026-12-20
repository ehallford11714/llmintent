"""Record of computation across layers, tokens, and generation steps."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mechcore.core.node import NodeRef
from mechcore.core.state import State


@dataclass
class Trace:
    prompt: str
    states: dict[str, State] = field(default_factory=dict)
    logits: np.ndarray | None = None
    tokens: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def add(self, state: State) -> None:
        self.states[state.ref.key()] = state

    def get(self, ref: NodeRef | str) -> State:
        key = ref if isinstance(ref, str) else ref.key()
        if key in self.states:
            return self.states[key]
        if isinstance(ref, NodeRef):
            for state in self.states.values():
                # Live exports already have selectors applied and require an exact address.
                if not state.meta.get("selected") and state.ref.matches(ref):
                    return state
        raise KeyError(f"trace has no state for {key}")

    def __getitem__(self, ref: NodeRef | str) -> np.ndarray:
        return self.get(ref).value

    def __iter__(self) -> Iterator[State]:
        return iter(self.states.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "n_states": len(self.states),
            "sites": list(self.states),
            "tokens": list(self.tokens),
            "logit_shape": None if self.logits is None else list(self.logits.shape),
            "meta": dict(self.meta),
        }

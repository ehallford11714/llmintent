"""Measurable property of a computation: Y = phi(G, x)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from mechcore.core.trace import Trace


@dataclass
class Observable:
    name: str
    fn: Callable[[Trace], Any]

    def measure(self, trace: Trace) -> Any:
        return self.fn(trace)

    @classmethod
    def last_logits(cls) -> "Observable":
        def _fn(trace: Trace) -> np.ndarray:
            if trace.logits is None:
                raise ValueError("trace has no logits")
            logits = np.asarray(trace.logits, dtype=np.float64)
            return logits[-1] if logits.ndim > 1 else logits

        return cls("last_logits", _fn)

    @classmethod
    def top_token(cls) -> "Observable":
        def _fn(trace: Trace) -> int:
            logits = Observable.last_logits().measure(trace)
            return int(np.argmax(logits))

        return cls("top_token", _fn)

    @classmethod
    def site_norm(cls, key: str) -> "Observable":
        def _fn(trace: Trace) -> float:
            return float(np.linalg.norm(trace[key]))

        return cls(f"norm:{key}", _fn)

"""Universal interpretability operator M = (R, T, W, E)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mechcore.core.trace import Trace
from mechcore.interventions.ops import Intervention


@dataclass
class InterpretabilityOperator:
    name: str
    read: Callable[[Trace], Any]
    transform: Callable[[Any], Any]
    write: Intervention | None
    evaluate: Callable[[Trace], Any]

    def run(self, model: Any, prompt: str) -> dict[str, Any]:
        clean = model.trace(prompt)
        reading = self.read(clean)
        transformed = self.transform(reading)
        if self.write is None:
            evaluated = self.evaluate(clean)
            return {
                "name": self.name,
                "wrote": False,
                "reading_shape": getattr(reading, "shape", None),
                "evaluation": evaluated if not hasattr(evaluated, "tolist") else evaluated.tolist(),
            }
        dirty = model.intervene(prompt, [self.write])
        return {
            "name": self.name,
            "wrote": True,
            "evaluation": self.evaluate(dirty),
            "transformed": transformed if not hasattr(transformed, "tolist") else transformed.tolist(),
        }

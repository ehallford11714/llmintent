"""Interpretability algebra: O, D, J, I, T, A, C, V."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class AlgebraOp:
    symbol: str
    name: str
    fn: Callable[..., Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    def compose(self, other: "AlgebraOp") -> "AlgebraOp":
        def _fn(*args: Any, **kwargs: Any) -> Any:
            return self.fn(other.fn(*args, **kwargs))

        return AlgebraOp(f"{self.symbol}∘{other.symbol}", f"{self.name}_after_{other.name}", _fn)


def observe(model: Any, prompt: str) -> Any:
    return model.trace(prompt)


def experiment_pipeline(model: Any, prompt: str, interventions: list[Any]) -> dict[str, Any]:
    """E = V ∘ C ∘ I ∘ O on a single prompt."""
    clean = observe(model, prompt)
    dirty = model.intervene(prompt, interventions)
    comparison = {
        "clean_top": int(clean.logits.argmax()),
        "dirty_top": int(dirty.logits.argmax()),
        "delta": float(dirty.logits.max() - clean.logits.max()),
    }
    comparison["validated"] = comparison["delta"] != 0.0
    comparison["composition"] = "V∘C∘I∘O"
    return comparison

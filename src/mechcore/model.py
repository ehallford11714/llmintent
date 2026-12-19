"""Model facade: trace, intervene, and run experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mechcore.core.graph import ComputationalGraph, transformer_graph
from mechcore.core.node import NodeRef
from mechcore.core.observable import Observable
from mechcore.core.state import State
from mechcore.core.trace import Trace
from mechcore.experiments.controls import negative_controls
from mechcore.experiments.experiment import Experiment, ExperimentResult
from mechcore.instrumentation.cache import ActivationCache, CaptureContract
from mechcore.interventions.ops import Intervention, Patch


def _prompt_vector(prompt: str, width: int) -> np.ndarray:
    rng = np.random.default_rng(abs(hash(prompt)) % (2**32))
    vec = rng.normal(size=width)
    vec[0] += 0.15 * len(prompt)
    return vec


@dataclass
class ArrayModel:
    """Tiny residual stack used for offline graph, trace, and intervention tests."""

    n_layers: int = 3
    width: int = 8
    vocab: int = 6
    model_id: str = "array-residual"
    seed: int = 0
    cache: ActivationCache = field(default_factory=ActivationCache)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.weights = [rng.normal(0.0, 0.3, size=(self.width, self.width)) for _ in range(self.n_layers)]
        self.readout = rng.normal(0.0, 0.4, size=(self.width, self.vocab))
        self.readout[0, 0] += 1.5
        self.graph = transformer_graph(self.n_layers)

    def trace(self, prompt: str) -> Trace:
        contract = CaptureContract(self.model_id, tuple(self.graph.nodes), prompt)
        cached = self.cache.get(contract)
        if cached is not None:
            return cached
        h = _prompt_vector(prompt, self.width)
        trace = Trace(prompt=prompt, meta={"model_id": self.model_id})
        trace.add(State(NodeRef(component="embed", tensor="output"), h))
        for layer, W in enumerate(self.weights):
            attn = np.tanh(h @ W)
            mlp = np.maximum(attn @ W.T, 0.0)
            h = h + 0.5 * attn + 0.5 * mlp
            trace.add(State(NodeRef(layer=layer, component="attention", subcomponent="head", tensor="output"), attn))
            trace.add(State(NodeRef(layer=layer, component="mlp", tensor="output"), mlp))
            trace.add(State(NodeRef(layer=layer, component="residual", tensor="post"), h))
        logits = h @ self.readout
        trace.logits = logits
        trace.add(State(NodeRef(component="unembed", tensor="logits"), logits))
        return self.cache.put(contract, trace)

    def intervene(self, prompt: str, interventions: list[Intervention]) -> Trace:
        h = _prompt_vector(prompt, self.width)
        ops = {item.target.key(): item for item in interventions}
        trace = Trace(prompt=prompt, meta={"model_id": self.model_id, "intervened": True})
        embed_ref = NodeRef(component="embed", tensor="output")
        if embed_ref.key() in ops:
            h = ops[embed_ref.key()].apply(h)
        trace.add(State(embed_ref, h))
        for layer, W in enumerate(self.weights):
            attn = np.tanh(h @ W)
            attn_ref = NodeRef(layer=layer, component="attention", subcomponent="head", tensor="output")
            if attn_ref.key() in ops:
                attn = ops[attn_ref.key()].apply(attn)
            mlp = np.maximum(attn @ W.T, 0.0)
            mlp_ref = NodeRef(layer=layer, component="mlp", tensor="output")
            if mlp_ref.key() in ops:
                mlp = ops[mlp_ref.key()].apply(mlp)
            h = h + 0.5 * attn + 0.5 * mlp
            resid_ref = NodeRef(layer=layer, component="residual", tensor="post")
            if resid_ref.key() in ops:
                h = ops[resid_ref.key()].apply(h)
            trace.add(State(attn_ref, attn))
            trace.add(State(mlp_ref, mlp))
            trace.add(State(resid_ref, h))
        logits = h @ self.readout
        trace.logits = logits
        return trace

    def experiment(
        self,
        prompt: str,
        interventions: list[Intervention],
        *,
        observable: Observable | None = None,
    ) -> ExperimentResult:
        clean = self.trace(prompt)
        dirty = self.intervene(prompt, interventions)
        controls = negative_controls(clean[NodeRef(layer=self.n_layers - 1, component="residual", tensor="post")])
        control_traces = {
            "identity_patch": self.intervene(
                prompt,
                [Patch(target=NodeRef(layer=self.n_layers - 1, component="residual", tensor="post"), source=clean[NodeRef(layer=self.n_layers - 1, component="residual", tensor="post")])],
            ),
            "random_steer": self.intervene(prompt, [controls["random_steer"]]),
        }
        return Experiment(self.model_id, prompt, observable or Observable.last_logits()).compare(
            clean,
            dirty,
            control_traces=control_traces,
            interventions=[item.to_dict() for item in interventions],
        )


class Model:
    """Public constructor. `from_pretrained` stays local unless a backend is supplied."""

    @staticmethod
    def array(**kwargs: Any) -> ArrayModel:
        return ArrayModel(**kwargs)

    @staticmethod
    def from_pretrained(name: str, **kwargs: Any) -> ArrayModel:
        # Default path is the offline residual stack. Live HF loading stays in LLMIntent.
        model = ArrayModel(model_id=name, **{k: v for k, v in kwargs.items() if k in {"n_layers", "width", "vocab", "seed"}})
        return model

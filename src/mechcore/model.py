"""Model facade: trace, intervene, and run experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mechcore.backends.transformerlens import TransformerLensBackend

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
    # Python's randomized hash made offline fixtures differ across processes.
    seed = int.from_bytes(sha256(prompt.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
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

    def extract_graph(self, **kwargs: Any) -> ComputationalGraph:
        from mechcore.graph.extract import extract_graph

        return extract_graph(self, **kwargs)

    def replay_from(self, source: str, value: np.ndarray, *, prompt: str, target: str) -> np.ndarray:
        """Replay the residual stack after writing ``value`` into ``source``."""
        h = np.asarray(value, dtype=np.float64).reshape(-1)
        start = 0
        if "/residual/" in source or source.startswith("L"):
            try:
                start = int(source.split("/")[0][1:]) + 1
            except ValueError:
                start = 0
        else:
            h = _prompt_vector(prompt, self.width)
        for layer, W in enumerate(self.weights):
            if layer < start:
                continue
            attn = np.tanh(h @ W)
            mlp = np.maximum(attn @ W.T, 0.0)
            h = h + 0.5 * attn + 0.5 * mlp
            key = NodeRef(layer=layer, component="residual", tensor="post").key()
            if key == target:
                return h
        return h @ self.readout

    def differentiate(self, source: str, target: str, *, prompt: str = "probe", method: str = "jacobian") -> dict[str, Any]:
        from mechcore.differential.engine import differentiate

        return differentiate(self, source=source, target=target, prompt=prompt, method=method)

    def register_feature_space(self, node: str, space: Any) -> None:
        if not hasattr(self, "feature_spaces"):
            self.feature_spaces = {}
        self.feature_spaces[node] = space

    def discover_circuit(self, prompt: str, *, method: str = "activation_patching", keep: int = 1) -> Any:
        from mechcore.circuits.discovery import discover_circuit

        return discover_circuit(self, prompt, method=method, keep=keep)

    def to_causal_graph(self) -> Any:
        from mechcore.causal.scm import scm_from_graph

        return scm_from_graph(self.graph)

    def causal_interactions(self, nodes: list[str], *, order: int = 2) -> dict[str, Any]:
        from mechcore.causal.interactions import causal_interactions
        from mechcore.interventions.ops import Ablate

        clean = float(np.max(self.trace("interaction probe").logits))

        def effect(combo: tuple[str, ...]) -> float:
            ops = []
            for key in combo:
                ops.append(Ablate(target=NodeRef.parse(key), mode="zero"))
            dirty = float(np.max(self.intervene("interaction probe", ops).logits))
            return clean - dirty

        return causal_interactions(nodes, effect, order=order)


class Model:
    """Explicit offline fixtures and live TransformerLens models."""

    @staticmethod
    def array(**kwargs: Any) -> ArrayModel:
        return ArrayModel(**kwargs)

    @staticmethod
    def from_pretrained(name: str, **kwargs: Any) -> TransformerLensBackend:
        """Load a checkpoint through TransformerLens. Loading errors propagate."""
        from mechcore.backends.transformerlens import TransformerLensBackend

        return TransformerLensBackend.from_pretrained(name, **kwargs)

    @staticmethod
    def from_transformerlens(model: Any, *, model_id: str | None = None) -> TransformerLensBackend:
        """Reuse an existing bridge without reloading weights or changing its mode."""
        from mechcore.backends.transformerlens import TransformerLensBackend

        return TransformerLensBackend(model, model_id=model_id)

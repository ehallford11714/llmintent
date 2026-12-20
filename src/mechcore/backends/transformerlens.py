"""Live TransformerLens execution with MechCore addresses and interventions.

TransformerLens is imported only when booting a bridge or requesting its patching
functions. Keep the native ActivationCache intact for attribution and analysis.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from mechcore.backends.tl_sites import Site, available_sites, resolve_site
from mechcore.core.node import NodeRef
from mechcore.core.state import State
from mechcore.core.trace import Trace
from mechcore.interventions.ops import EdgePatch, Intervention, Patch
from mechcore.interventions.torch_ops import apply_torch, select_torch

if TYPE_CHECKING:
    from torch import Tensor
    from transformer_lens.ActivationCache import ActivationCache

Address = NodeRef | str


def _ref(node: Address) -> NodeRef:
    return node if isinstance(node, NodeRef) else NodeRef(component="custom", path=node)


def _nodes(nodes: Iterable[Address]) -> tuple[Address, ...]:
    if isinstance(nodes, (str, NodeRef)):
        return (nodes,)
    return tuple(nodes)


class _MatchedPatch(Patch):
    """A trace donor must match every selected axis, including the batch."""


@dataclass
class TransformerLensTrace:
    """Logits retain the caller's autograd mode. TL's cache holds detached tensors."""

    logits: Tensor
    cache: ActivationCache
    backend: TransformerLensBackend
    prompt: str
    edits: tuple[dict[str, Any], ...] = ()

    def _tensor(self, site: Site) -> Tensor:
        # Look up exact registry names only. TL shorthand can reinterpret unknown keys.
        entries = self.cache.cache_dict
        for name in (site.name, site.canonical_name):
            if name in entries and entries[name] is not None:
                value = entries[name]
                return site.view(value)
        raise KeyError(f"{site.name} was not captured. Include it in trace(nodes=...).")

    def activation(self, node: Address) -> Tensor:
        """Read one full activation or a batch-preserving head/token/neuron view."""
        site = self.backend.resolve(node)
        value = self._tensor(site)
        if isinstance(node, str) or (node.index is None and node.token is None):
            return value
        return select_torch(
            node, value, token_axis=site.token_axis, index_axis=site.index_axis
        )

    __getitem__ = activation

    def to_trace(
        self, nodes: Iterable[Address], *, include_logits: bool = True
    ) -> Trace:
        """Export just the specified readings for CPU analysis, storage or replay."""
        trace = Trace(
            prompt=self.prompt,
            meta={
                "backend": "transformerlens",
                "model_id": self.backend.model_id,
                "interventions": list(self.edits),
            },
        )
        if include_logits:
            value = self.logits.detach().cpu()
            if value.is_floating_point() and value.element_size() < 4:
                value = value.float()
            trace.logits = value.numpy().copy()
        for node in _nodes(nodes):
            value = self.activation(node).detach().cpu()
            if value.is_floating_point() and value.element_size() < 4:
                value = value.float()
            trace.add(
                State(
                    _ref(node),
                    value.numpy().copy(),
                    meta={"hook": self.backend.resolve(node).name, "selected": True},
                )
            )
        return trace


class TransformerLensBackend:
    """Use a live local bridge. Native methods and weights are available on .model."""

    def __init__(self, model: Any, *, model_id: str | None = None):
        if not all(
            callable(getattr(model, k, None))
            for k in ("run_with_cache", "run_with_hooks", "hooks")
        ):
            raise TypeError(
                "Expected a TransformerLens bridge with cache and hook support"
            )
        self.model = model
        self.model_id = (
            model_id or getattr(model.cfg, "model_name", None) or type(model).__name__
        )

    @classmethod
    def from_pretrained(cls, name: str, **kwargs: Any) -> TransformerLensBackend:
        try:
            from transformer_lens.model_bridge import TransformerBridge
        except ModuleNotFoundError as exc:
            if exc.name not in ("transformer_lens", "transformer_lens.model_bridge"):
                raise
            raise ImportError(
                "Install the live backend with pip install 'llmintent[transformerlens]'"
            ) from exc

        if not kwargs.get("load_weights", True) and kwargs.get("hf_model") is None:
            raise ValueError(
                "from_pretrained requires weights. Use Model.from_transformerlens for a custom bridge."
            )
        bridge = TransformerBridge.boot_transformers(name, **kwargs)
        bridge.eval()
        return cls(bridge, model_id=name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.model(*args, **kwargs)

    @property
    def cfg(self) -> Any:
        return self.model.cfg

    @property
    def hook_dict(self) -> Any:
        return self.model.hook_dict

    def hooks(self, *args: Any, **kwargs: Any) -> Any:
        return self.model.hooks(*args, **kwargs)

    def run_with_hooks(self, *args: Any, **kwargs: Any) -> Any:
        return self.model.run_with_hooks(*args, **kwargs)

    def run_with_cache(self, *args: Any, **kwargs: Any) -> Any:
        return self.model.run_with_cache(*args, **kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        return self.model.generate(*args, **kwargs)

    def resolve(self, node: Address) -> Site:
        return resolve_site(self.model, node)

    def available_sites(self) -> tuple[Site, ...]:
        return available_sites(self.model)

    def identify(self) -> dict[str, Any]:
        return {
            "backend": "transformerlens",
            "model_id": self.model_id,
            "sites": [asdict(s) for s in self.available_sites()],
        }

    def trace(
        self, inputs: Any, *, nodes: Iterable[Address] | None = None, **kwargs: Any
    ) -> TransformerLensTrace:
        """Cache full batched tensors for the requested sites. None captures all, [] only logits."""
        return self.intervene(inputs, (), nodes=nodes, **kwargs)

    def intervene(
        self,
        inputs: Any,
        interventions: Iterable[Intervention],
        *,
        nodes: Iterable[Address] | None = None,
        prompt: str | None = None,
        **kwargs: Any,
    ) -> TransformerLensTrace:
        """Compose edits in caller order at each site, then capture the edited activations."""
        # A sliced or squeezed cache could silently turn a batch index into a head
        # index. Leave those and non-logit outputs to the native execution API.
        reserved = {
            "remove_batch_dim",
            "return_cache_object",
            "pos_slice",
            "stop_at_layer",
            "incl_bwd",
            "fwd_hooks",
            "bwd_hooks",
            "reset_hooks_end",
            "clear_contexts",
        }
        if (
            reserved.intersection(kwargs)
            or kwargs.get("return_type", "logits") != "logits"
        ):
            raise ValueError(
                "Use run_with_cache or run_with_hooks for native cache layouts, hooks or non-logit outputs"
            )
        requested = () if nodes is None else _nodes(nodes)
        if nodes is not None:
            if "names_filter" in kwargs:
                raise ValueError("Specify either nodes or names_filter")
            kwargs["names_filter"] = list(
                dict.fromkeys(self.resolve(n).name for n in requested)
            )

        ops = tuple(interventions)
        grouped: dict[str, list[tuple[Site, Intervention]]] = {}
        for op in ops:
            if isinstance(op, EdgePatch):
                raise NotImplementedError(
                    "Use patching('get_act_patch_direct_path', ...) to isolate an edge"
                )
            if not isinstance(op.target, NodeRef):
                raise TypeError("Interventions require a NodeRef target")
            site = self.resolve(op.target)
            grouped.setdefault(site.canonical_name, []).append((site, op))

        fired: set[str] = set()

        def writer(name: str, edits: Sequence[tuple[Site, Intervention]]):
            def edit(value: Tensor, hook: Any) -> Tensor:
                for site, op in edits:
                    native_shape = value.shape
                    value = site.view(value)
                    axes = {
                        "token_axis": site.token_axis,
                        "index_axis": site.index_axis,
                    }
                    if isinstance(op, _MatchedPatch):
                        shape = select_torch(op.target, value, **axes).shape
                        if op.source.shape != shape:
                            raise ValueError(
                                f"Selected donor shape {op.source.shape} must match recipient {shape}"
                            )
                    value = apply_torch(op, value, **axes).reshape(native_shape)
                fired.add(name)
                return value

            return edit

        if grouped:
            writers = [(name, writer(name, edits)) for name, edits in grouped.items()]
            with self.hooks(fwd_hooks=writers):
                logits, cache = self.run_with_cache(inputs, **kwargs)
            missing = grouped.keys() - fired
            if missing:
                raise RuntimeError(f"Interventions did not run at {sorted(missing)}")
        else:
            logits, cache = self.run_with_cache(inputs, **kwargs)

        if prompt is None:
            prompt = inputs if isinstance(inputs, str) else ""
        result = TransformerLensTrace(
            logits, cache, self, prompt, tuple(op.to_dict() for op in ops)
        )
        for node in requested:
            # Check that the hook fired and selectors are valid.
            result.activation(node)
        return result

    def patch(
        self,
        inputs: Any,
        donor: TransformerLensTrace,
        nodes: Iterable[Address],
        *,
        capture: Iterable[Address] | None = None,
        **kwargs: Any,
    ) -> TransformerLensTrace:
        """Copy matched positions from a clean run of this model into the current run."""
        if donor.backend.model is not self.model:
            raise ValueError(
                "Donor must be from this model. For transfers, align tensors explicitly with Patch."
            )
        targets = _nodes(nodes)
        if not targets:
            raise ValueError("Provide at least one patch target")
        ops = [
            _MatchedPatch(target=_ref(n), source=donor.activation(n)) for n in targets
        ]
        return self.intervene(inputs, ops, nodes=capture, **kwargs)

    def attribution_patch(
        self,
        inputs: Any,
        donor: TransformerLensTrace,
        nodes: Iterable[NodeRef],
        score: Callable[[Tensor], Tensor],
    ) -> dict[NodeRef, Tensor]:
        """Estimate signed first-order effects. Confirm candidates with patch()."""
        from mechcore.attribution.lens import attribution_patch

        return attribution_patch(self, inputs, donor, tuple(nodes), score)

    def patching(self, method: str, *args: Any, **kwargs: Any) -> Any:
        """Run a native TL activation or direct-path sweep, preserving its result type."""
        from transformer_lens import patching

        fn = getattr(patching, method, None)
        if not (
            method.startswith("get_act_patch_") or method == "generic_activation_patch"
        ) or not callable(fn):
            raise ValueError(f"Unknown TransformerLens patching method {method!r}")
        return fn(self.model, *args, **kwargs)

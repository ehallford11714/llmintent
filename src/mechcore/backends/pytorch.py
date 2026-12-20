"""Differentiable instrumentation for an ordered list of PyTorch modules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from numbers import Integral
from typing import TYPE_CHECKING, Any

from mechcore.core.node import NodeRef
from mechcore.core.state import State
from mechcore.core.trace import Trace
from mechcore.interventions.ops import Intervention
from mechcore.interventions.torch_ops import apply_torch

if TYPE_CHECKING:
    import torch


def _site(layer: int) -> NodeRef:
    return NodeRef(layer=layer, tensor="post")


def _logits(output: Any) -> torch.Tensor:
    import torch

    if isinstance(output, Mapping):
        output = output["logits"]
    elif hasattr(output, "logits"):
        output = output.logits
    elif isinstance(output, tuple):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise TypeError(
            "expected a tensor, a tuple starting with logits, or an output with logits"
        )
    return output


class TorchBackend:
    """Hook the output of each supplied layer, in [batch, token, width] or [batch, width] order."""

    def __init__(self, model: Any, layers: list[Any], *, model_id: str = "torch"):
        self.model = model
        self.layers = list(layers)
        self.model_id = model_id
        if len({id(layer) for layer in self.layers}) != len(self.layers):
            raise ValueError("shared modules need distinct call-site hooks")

    def identify(self) -> dict[str, Any]:
        # Only advertise anchors the backend can actually capture and edit.
        names = {id(module): name for name, module in self.model.named_modules()}
        sites = []
        for i, module in enumerate(self.layers):
            ref = _site(i)
            sites.append(
                {
                    "anchor": ref.key(),
                    "backend": "pytorch",
                    "module": names.get(id(module), type(module).__name__),
                    "kind": type(module).__name__,
                    "hooks": ["forward"],
                    "ref": ref.to_dict(),
                }
            )
        return {"backend": "pytorch", "sites": sites}

    def _layer(self, layer: int | None) -> int:
        if (
            isinstance(layer, bool)
            or not isinstance(layer, Integral)
            or not 0 <= layer < len(self.layers)
        ):
            raise ValueError(
                f"expected an explicit layer in [0, {len(self.layers)}), got {layer}"
            )
        return int(layer)

    def run_with_cache(
        self,
        inputs: Any,
        interventions: Iterable[Intervention] = (),
        *,
        layers: Iterable[int] | None = None,
        **model_kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run one forward pass in the caller's current grad and training modes.

        Cache keys are residual/post NodeRef keys. Supply layers=[] for logits
        only. Interventions execute in order even on uncached layers. A mapping
        of inputs is passed as keyword arguments, e.g. input_ids and attention_mask.
        """
        import torch

        capture = (
            set(range(len(self.layers)))
            if layers is None
            else {self._layer(i) for i in layers}
        )
        edits: dict[int, list[Intervention]] = {}
        for op in interventions:
            ref = op.target
            layer = self._layer(ref.layer)
            if (
                ref.component != "residual"
                or ref.tensor not in {"post", "output"}
                or any(
                    x is not None
                    for x in (
                        ref.subcomponent,
                        ref.expert,
                        ref.step,
                        ref.modality,
                        ref.path,
                    )
                )
            ):
                raise ValueError(f"expected a residual layer output, got {ref.key()}")
            edits.setdefault(layer, []).append(op)

        cache: dict[str, torch.Tensor] = {}
        seen: set[int] = set()

        def make_hook(i: int):
            def hook(_module, _args, output):
                if i in seen:
                    raise RuntimeError(
                        f"layer {i} ran repeatedly and requires call-site indexing"
                    )
                seen.add(i)
                packed = isinstance(output, tuple)
                hidden = output[0] if packed else output
                if not isinstance(hidden, torch.Tensor):
                    raise TypeError(
                        f"layer {i} must return a tensor or tuple starting with a tensor"
                    )
                for op in edits.get(i, ()):
                    hidden = apply_torch(
                        op, hidden, token_axis=1 if hidden.ndim == 3 else None
                    )
                if i in capture:
                    cache[_site(i).key()] = hidden
                if i not in edits:
                    return None
                if not packed:
                    return hidden
                if hasattr(output, "_fields"):
                    return type(output)(hidden, *output[1:])
                return (hidden, *output[1:])

            return hook

        with ExitStack() as stack:
            for i in sorted(capture | edits.keys()):
                handle = self.layers[i].register_forward_hook(make_hook(i))
                stack.callback(handle.remove)
            if isinstance(inputs, Mapping):
                output = self.model(**inputs, **model_kwargs)
            else:
                output = self.model(inputs, **model_kwargs)
        expected = set(edits)
        if layers is not None:
            expected.update(capture)
        if missing := expected - seen:
            raise RuntimeError(f"requested layers did not execute: {sorted(missing)}")
        return _logits(output), cache

    def trace(self, inputs: Any, *, prompt: str = "", **kwargs: Any) -> Trace:
        return self.intervene(inputs, [], prompt=prompt, **kwargs)

    def intervene(
        self,
        inputs: Any,
        interventions: list[Intervention],
        *,
        prompt: str = "",
        **kwargs: Any,
    ) -> Trace:
        """Return a detached NumPy snapshot, restoring mixed train/eval modes on exit."""
        import torch

        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            with torch.no_grad():
                logits, cache = self.run_with_cache(inputs, interventions, **kwargs)
        finally:
            for module, training in modes:
                module.training = training
        trace = Trace(
            prompt=prompt,
            meta={
                "backend": "pytorch",
                "model_id": self.model_id,
                "intervened": bool(interventions),
            },
        )
        # Copy snapshots so an identity module cannot alias caller-owned input.
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        trace.logits = logits.detach().to(device="cpu", dtype=dtype, copy=True).numpy()
        for key, hidden in cache.items():
            trace.add(
                State(
                    NodeRef.parse(key),
                    hidden.detach()
                    .to(device="cpu", dtype=torch.float64, copy=True)
                    .numpy(),
                )
            )
        return trace

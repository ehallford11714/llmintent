"""First-order activation patch estimates on a live TransformerLens graph."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import torch

from mechcore.core.node import NodeRef
from mechcore.interventions.torch_ops import select_torch

if TYPE_CHECKING:
    from mechcore.backends.transformerlens import (
        TransformerLensBackend,
        TransformerLensTrace,
    )


@torch.enable_grad()
def attribution_patch(
    backend: TransformerLensBackend,
    inputs: Any,
    donor: TransformerLensTrace,
    nodes: Iterable[NodeRef],
    score: Callable[[torch.Tensor], torch.Tensor],
) -> dict[NodeRef, torch.Tensor]:
    """Estimate the signed change in a scalar score for each donor patch.

    For each node, sum the returned tensor over its entries to estimate the
    effect of patching that node alone. Adding scores from successive layers
    can double-count paths. Confirm candidates with an actual backend.patch.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            "Attribution needs autograd. Run outside torch.inference_mode()."
        )
    if donor.backend.model is not backend.model:
        raise ValueError("Donor must be from this model")
    targets = tuple(nodes)
    if not targets or not all(isinstance(node, NodeRef) for node in targets):
        raise ValueError("Provide at least one NodeRef")
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate attribution target")
    sites = {node: backend.resolve(node) for node in targets}
    sources = {node: donor.activation(node) for node in targets}
    names = dict.fromkeys(site.canonical_name for site in sites.values())
    live: dict[str, torch.Tensor] = {}

    def capture(name: str):
        def save(value: torch.Tensor, hook: Any) -> torch.Tensor:
            if name in live:
                raise RuntimeError(f"Ambiguous repeated hook {name}")
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise TypeError(
                    f"Attribution requires a floating-point tensor at {name}"
                )
            # A new differentiable site also works for frozen models. Keep the
            # upstream graph intact when another requested hook precedes this one.
            live[name] = value.clone().requires_grad_(True)
            return live[name]

        return save

    logits = backend.run_with_hooks(inputs, fwd_hooks=[(n, capture(n)) for n in names])
    if missing := names.keys() - live.keys():
        raise RuntimeError(f"Attribution hooks did not fire at {sorted(missing)}")
    metric = score(logits)
    if (
        not isinstance(metric, torch.Tensor)
        or metric.ndim
        or not metric.requires_grad
        or not metric.is_floating_point()
    ):
        raise ValueError("score must return a differentiable real scalar tensor")
    gradients = dict(zip(live, torch.autograd.grad(metric, tuple(live.values()))))
    result = {}
    with torch.no_grad():
        for node, site in sites.items():
            value = live[site.canonical_name]
            value = site.view(value)
            axes = {"token_axis": site.token_axis, "index_axis": site.index_axis}
            selected = select_torch(node, value, **axes)
            source = sources[node].to(selected)
            if source.shape != selected.shape:
                raise ValueError(f"Mismatched donor shape for {node.key()}")
            grad = select_torch(node, site.view(gradients[site.canonical_name]), **axes)
            # A causal attention mask can have identical -infinity entries.
            delta = torch.where(source == selected, 0.0, source - selected)
            result[node] = delta * grad
    return result

"""Batched residual replacements at a fixed causal language model block."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from inspect import signature

import numpy as np
import torch

from llmintent.models import get_transformer_layers


@dataclass
class WorkspaceModelPair:
    """Two captured residuals and a scorer bound to the original source prompt.

    `source_logits` and `donor_logits` each give [source, donor] next-token
    logits on the corresponding unmodified prompt.
    `forward_calls` counts successful scoring batches, excluding the two captures.
    """

    h_source: np.ndarray
    h_donor: np.ndarray
    source_logits: np.ndarray
    donor_logits: np.ndarray
    _score: Callable[[np.ndarray], np.ndarray] | None = field(repr=False)
    forward_calls: int = field(default=0, init=False)

    def score_batch(self, states: np.ndarray) -> np.ndarray:
        """Replace [batch, hidden] residuals and return [source, donor] logits per row."""
        if self._score is None:
            raise RuntimeError(
                "score_batch requires an active workspace_model_pair context"
            )
        x = np.asarray(states)
        if (
            x.ndim != 2
            or not x.shape[0]
            or x.shape[1] != self.h_source.size
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()
        ):
            raise ValueError("states must be a finite, real [batch, hidden] matrix")
        scores = self._score(np.ascontiguousarray(x, dtype=np.float64))
        self.forward_calls += 1
        return scores


def _integer(value: int, name: str) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    raise ValueError(f"{name} must be an integer")


def _prompt(
    ids, device: torch.device, vocab: int | None, position: int
) -> torch.Tensor:
    try:
        t = torch.as_tensor(ids)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("prompt IDs must be an integer sequence") from exc
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if t.ndim != 2 or t.shape[0] != 1 or not t.shape[1]:
        raise ValueError(
            "prompt IDs must have shape [tokens] or [1, tokens] and be nonempty"
        )
    if t.dtype == torch.bool or t.is_floating_point() or t.is_complex():
        raise ValueError("prompt IDs must be integers")
    if not -t.shape[1] <= position < t.shape[1]:
        raise ValueError("position must be valid for both prompts")
    # Freeze the input even when a caller reuses its original token buffer.
    t = t.to(device=device, dtype=torch.long, copy=True)
    if t.min() < 0 or (vocab is not None and t.max() >= vocab):
        raise ValueError("prompt IDs outside the input vocabulary")
    return t


def _logits(output, batch: int, targets: list[int]) -> np.ndarray:
    if isinstance(output, dict):
        logits = output.get("logits")
    elif isinstance(output, tuple) and output:
        logits = output[0]
    else:
        logits = getattr(output, "logits", output)
    if (
        not isinstance(logits, torch.Tensor)
        or logits.ndim != 3
        or logits.shape[0] != batch
        or not logits.shape[1]
        or not logits.is_floating_point()
    ):
        raise ValueError("model must return [batch, tokens, vocabulary] logits")
    if max(targets) >= logits.shape[-1]:
        raise ValueError("target ID outside the output vocabulary")
    result = logits[:, -1, targets].to(device="cpu", dtype=torch.float64).numpy()
    if not np.isfinite(result).all():
        raise ValueError("model produced nonfinite target logits")
    return result


@contextmanager
def workspace_model_pair(
    model: torch.nn.Module,
    source_ids,
    donor_ids,
    *,
    layer: int,
    source_target: int,
    donor_target: int,
    position: int = -1,
) -> Iterator[WorkspaceModelPair]:
    """Capture two block outputs, then score replacements in the source context.

    Pass an eager causal LM (e.g. `bundle.model`) and two unpadded token sequences,
    each shaped [tokens] or [1, tokens]. Block numbers start at zero. A negative
    position counts back separately from each prompt's end. The score is always
    the next-token logit at the final source position, even for earlier edits.

    Each scoring batch reruns the full source prompt with caching disabled.
    Use the model exclusively during the context, since eval mode and forward
    hooks affect all users of the same module. Scoring closes on context exit.
    """
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch causal language model")
    layer = _integer(layer, "layer")
    position = _integer(position, "position")
    targets = [
        _integer(source_target, "source_target"),
        _integer(donor_target, "donor_target"),
    ]
    if min(targets) < 0 or targets[0] == targets[1]:
        raise ValueError("targets must be distinct nonnegative token IDs")
    layers = get_transformer_layers(model)
    if not 0 <= layer < len(layers):
        raise ValueError(f"layer must lie in [0, {len(layers)})")
    block = layers[layer]
    embeddings = (
        model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    )
    weight = getattr(embeddings, "weight", None)
    device = (
        weight.device
        if weight is not None
        else next(model.parameters(), torch.empty(0)).device
    )
    vocab = weight.shape[0] if weight is not None else None
    source = _prompt(source_ids, device, vocab, position)
    donor = _prompt(donor_ids, device, vocab, position)
    # For supporting HF models avoid materializing batch × prompt × vocabulary.
    params = signature(model.forward).parameters
    options = {"use_cache": False}
    if "logits_to_keep" in params:
        options["logits_to_keep"] = 1

    @torch.inference_mode()
    def run(
        ids: torch.Tensor,
        states: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        fired = False
        captured = None

        def hook(_layer, _args, output):
            nonlocal fired, captured
            if fired:
                raise RuntimeError("selected block ran more than once per forward")
            fired = True
            h = output[0] if isinstance(output, tuple) and output else output
            if (
                not isinstance(h, torch.Tensor)
                or h.ndim != 3
                or h.shape[:2] != ids.shape
                or not h.shape[-1]
                or not h.is_floating_point()
            ):
                raise ValueError(
                    "block must return [batch, tokens, hidden] or a tuple starting with it"
                )
            if states is None:
                captured = (
                    h[0, position]
                    .to(device="cpu", dtype=torch.float64, copy=True)
                    .numpy()
                )
                if not np.isfinite(captured).all():
                    raise ValueError("model produced a nonfinite residual")
                return None
            patch = torch.as_tensor(states, device=h.device, dtype=h.dtype)
            if patch.shape != h[:, position].shape or not torch.isfinite(patch).all():
                raise ValueError(
                    "states incompatible with model hidden size or precision"
                )
            edited = h.clone()
            edited[:, position] = patch
            return (edited, *output[1:]) if isinstance(output, tuple) else edited

        handle = block.register_forward_hook(hook)
        try:
            output = model(input_ids=ids, **options)
        finally:
            handle.remove()
        if not fired:
            raise RuntimeError("selected block did not run during forward")
        return captured, _logits(output, len(ids), targets)

    def score(states: np.ndarray) -> np.ndarray:
        _, scores = run(source.repeat(len(states), 1), states)
        return scores

    modes = [(module, module.training) for module in model.modules()]
    pair = None
    try:
        model.eval()
        hs, source_logits = run(source)
        hd, donor_logits = run(donor)
        if hs is None or hd is None or hs.shape != hd.shape:
            raise ValueError("source and donor residuals must have the same dimension")
        pair = WorkspaceModelPair(hs, hd, source_logits[0], donor_logits[0], score)
        yield pair
    finally:
        if pair is not None:
            pair._score = None
        # Preserve deliberately mixed modes (e.g. an individually frozen block).
        for module, training in modes:
            module.training = training


__all__ = ["WorkspaceModelPair", "workspace_model_pair"]

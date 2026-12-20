"""Controlled joint activation patches on aligned batches of token IDs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mechcore.core.node import NodeRef
from mechcore.experiments.uncertainty import bootstrap_delta

if TYPE_CHECKING:
    from mechcore.backends.transformerlens import (
        TransformerLensBackend,
        TransformerLensTrace,
    )


@torch.no_grad()
def paired_patch_experiment(
    backend: TransformerLensBackend,
    clean_tokens: torch.Tensor,
    corrupt_tokens: torch.Tensor,
    nodes: Sequence[NodeRef],
    score: Callable[[torch.Tensor], torch.Tensor],
    *,
    seed: int = 0,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Measure a joint patch with three donor traces and three patched passes.

    Supply independent, aligned clean/corrupt pairs without padding. The same
    deterministic score function must yield one real value per row of logits.
    In particular, hold target labels fixed across conditions. Identity patches
    write the corrupt states back. Mismatches use a random cycle of donor rows,
    which can still share token content. Check the row assignments and identity
    drift before interpreting any effects.

    The 95% percentile intervals resample independent pairs. The std field
    reports the standard deviation of the bootstrap means. The mismatched
    contrast is descriptive because each donor also appears in another pair.
    Rows can be passed to pandas.DataFrame.from_records for DataMine.
    """
    for batch in (clean_tokens, corrupt_tokens):
        if not isinstance(batch, torch.Tensor) or batch.ndim != 2:
            raise ValueError("expected [batch, sequence] token tensors")
        if batch.dtype not in (torch.int32, torch.int64):
            raise TypeError("token IDs must be int32 or int64")
    size, length = clean_tokens.shape
    if clean_tokens.shape != corrupt_tokens.shape or size < 2 or not length:
        raise ValueError("expected matching batches of at least two nonempty sequences")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot < 2:
        raise ValueError("n_boot must be an integer >= 2")
    nodes = tuple(nodes)
    if not nodes or not all(isinstance(node, NodeRef) for node in nodes):
        raise ValueError("provide at least one NodeRef")
    if len(set(nodes)) != len(nodes):
        raise ValueError("duplicate patch target")
    if getattr(getattr(backend, "model", None), "training", False):
        raise ValueError("call backend.model.eval() before comparing patches")

    # One random cycle guarantees no fixed points, even for a batch of two.
    order = np.random.default_rng(seed).permutation(size)
    donor = np.empty_like(order)
    donor[order] = np.roll(order, 1)

    def measure(trace: TransformerLensTrace) -> np.ndarray:
        logits = trace.logits
        if (
            not isinstance(logits, torch.Tensor)
            or logits.ndim != 3
            or logits.shape[:2] != (size, length)
            or not logits.shape[2]
        ):
            raise ValueError("expected logits shaped [batch, sequence, vocabulary]")
        values = score(logits)
        if not isinstance(values, torch.Tensor) or values.shape != (size,) or values.is_complex():
            raise ValueError("score must return a real tensor of shape [batch]")
        # Copy so a score sliced from a large logits tensor cannot retain it.
        result = values.detach().to(device="cpu", dtype=torch.float64, copy=True).numpy()
        if not np.isfinite(result).all():
            raise ValueError("score must return only finite values")
        return result

    def patch_scores(source: TransformerLensTrace) -> np.ndarray:
        return measure(backend.patch(corrupt_tokens, source, nodes, capture=[]))

    baseline = backend.trace(corrupt_tokens, nodes=nodes)
    corrupt = measure(baseline)
    identity = patch_scores(baseline)
    del baseline

    source = backend.trace(clean_tokens, nodes=nodes)
    clean = measure(source)
    matched = patch_scores(source)
    del source

    shuffled = clean_tokens.index_select(0, torch.as_tensor(donor, device=clean_tokens.device))
    mismatch = patch_scores(backend.trace(shuffled, nodes=nodes))

    rows = [
        {
            "pair": i,
            "mismatch_donor": int(donor[i]),
            "clean": float(clean[i]),
            "corrupt": float(corrupt[i]),
            "identity": float(identity[i]),
            "matched": float(matched[i]),
            "mismatch": float(mismatch[i]),
            "matched_effect": float(matched[i] - corrupt[i]),
            "matched_minus_mismatch": float(matched[i] - mismatch[i]),
        }
        for i in range(size)
    ]
    return {
        "schema": "llmintent.paired_patch/v1",
        "model_id": getattr(backend, "model_id", None),
        "nodes": [node.to_dict() for node in nodes],
        "seed": seed,
        "n_boot": n_boot,
        "confidence_level": 0.95,
        "matched_effect": bootstrap_delta(corrupt, matched, n_boot=n_boot, seed=seed),
        "identity_effect": bootstrap_delta(corrupt, identity, n_boot=n_boot, seed=seed),
        "identity_max_abs_delta": float(np.abs(identity - corrupt).max()),
        "matched_minus_mismatch": float((matched - mismatch).mean()),
        "rows": rows,
    }

"""Negative controls for intervention experiments."""

from __future__ import annotations

from typing import Any

import numpy as np

from mechcore.core.node import NodeRef
from mechcore.interventions.ops import Ablate, Patch, Steer


def negative_controls(
    state: np.ndarray,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(state, dtype=np.float64)
    width = arr.shape[-1]
    rand_idx = tuple(int(i) for i in rng.choice(width, size=max(1, width // 8), replace=False))
    rand_dir = rng.normal(size=width)
    rand_dir /= max(float(np.linalg.norm(rand_dir)), 1e-12)
    target = NodeRef(component="residual", tensor="post")
    return {
        "zero_ablation": Ablate(target=target, mode="zero", indices=rand_idx),
        "random_steer": Steer(target=target, direction=rand_dir, coefficient=1.0),
        "identity_patch": Patch(target=target, source=arr),
        "random_indices": list(rand_idx),
    }

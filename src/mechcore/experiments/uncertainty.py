"""Uncertainty for intervention effects."""

from __future__ import annotations

import numpy as np


def bootstrap_delta(
    baseline: np.ndarray,
    intervened: np.ndarray,
    *,
    n_boot: int = 64,
    seed: int = 0,
) -> dict[str, float]:
    base = np.asarray(baseline, dtype=np.float64).reshape(-1)
    new = np.asarray(intervened, dtype=np.float64).reshape(-1)
    n = min(len(base), len(new))
    delta = new[:n] - base[:n]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples.append(float(np.mean(delta[idx])))
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "mean": float(np.mean(delta)),
        "std": float(np.std(delta)),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "n": float(n),
    }

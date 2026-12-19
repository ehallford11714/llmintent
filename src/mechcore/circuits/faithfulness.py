"""Circuit faithfulness: recovered behavior versus the intact computation."""

from __future__ import annotations

import numpy as np


def circuit_faithfulness(full: np.ndarray, circuit: np.ndarray) -> dict[str, float]:
    a = np.asarray(full, dtype=np.float64).reshape(-1)
    b = np.asarray(circuit, dtype=np.float64).reshape(-1)
    n = min(len(a), len(b))
    err = float(np.mean((a[:n] - b[:n]) ** 2))
    denom = float(np.mean(a[:n] ** 2)) + 1e-12
    return {"mse": err, "relative_mse": err / denom, "faithful": float(err / denom <= 0.1)}

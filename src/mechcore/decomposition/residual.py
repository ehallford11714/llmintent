"""Residual-stream decomposition."""

from __future__ import annotations

import numpy as np


def residual_delta(pre: np.ndarray, post: np.ndarray) -> dict[str, float]:
    a = np.asarray(pre, dtype=np.float64)
    b = np.asarray(post, dtype=np.float64)
    delta = b - a
    return {
        "delta_norm": float(np.linalg.norm(delta)),
        "pre_norm": float(np.linalg.norm(a)),
        "post_norm": float(np.linalg.norm(b)),
        "cosine": float(
            np.dot(a.reshape(-1), b.reshape(-1))
            / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
        ),
    }

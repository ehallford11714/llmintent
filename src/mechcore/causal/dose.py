"""Intervention dose-response curves."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np


def dose_response(
    doses: Sequence[float],
    outcome_fn: Callable[[float], float],
) -> dict[str, Any]:
    xs = [float(a) for a in doses]
    ys = [float(outcome_fn(a)) for a in xs]
    arr = np.asarray(ys, dtype=np.float64)
    diffs = np.diff(arr) if arr.size > 1 else np.array([0.0])
    sign_changes = int(np.sum(np.diff(np.sign(diffs)) != 0)) if diffs.size > 1 else 0
    sat = bool(arr.size > 3 and abs(arr[-1] - arr[-2]) < 0.05 * (abs(arr[-1] - arr[0]) + 1e-8))
    return {
        "doses": xs,
        "responses": ys,
        "range": float(arr.max() - arr.min()) if arr.size else 0.0,
        "monotone": bool(np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9)),
        "sign_changes": sign_changes,
        "saturated": sat,
        "notes": [
            "A nonlinear dose curve is a response diagnostic, not a saturation-theory proof.",
        ],
    }

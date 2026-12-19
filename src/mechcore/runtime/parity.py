"""Numerical verification against native execution."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def numerical_parity(
    native: np.ndarray,
    instrumented: np.ndarray,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> dict[str, Any]:
    a = np.asarray(native, dtype=np.float64)
    b = np.asarray(instrumented, dtype=np.float64)
    max_abs = float(np.max(np.abs(a - b))) if a.size else 0.0
    ok = bool(np.allclose(a, b, atol=atol, rtol=rtol))
    return {"parity": ok, "max_abs": max_abs, "atol": atol, "rtol": rtol}


def unmodified_execution(run_native: Callable[[], np.ndarray], run_hooked: Callable[[], np.ndarray]) -> dict[str, Any]:
    native = np.asarray(run_native(), dtype=np.float64)
    hooked = np.asarray(run_hooked(), dtype=np.float64)
    report = numerical_parity(native, hooked)
    report["unmodified"] = report["parity"]
    return report

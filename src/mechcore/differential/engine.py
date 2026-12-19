"""Matrix-free differential engine: JVP, VJP, Jacobian, Hessian-vector."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

ArrayFn = Callable[[np.ndarray], np.ndarray]


def _vec(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(-1)


def jvp(fn: ArrayFn, x: np.ndarray, v: np.ndarray, *, eps: float = 1e-4) -> np.ndarray:
    x = _vec(x)
    v = _vec(v)
    return (_vec(fn(x + eps * v)) - _vec(fn(x - eps * v))) / (2.0 * eps)


def vjp(fn: ArrayFn, x: np.ndarray, u: np.ndarray, *, eps: float = 1e-4) -> np.ndarray:
    """VJP via Jacobian-vector products on basis directions when dim is small, else finite differences of <f,u>."""
    x = _vec(x)
    u = _vec(u)
    y = _vec(fn(x))
    if y.shape != u.shape:
        raise ValueError("cotangent must match the function output")
    grad = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = 1.0
        grad[i] = float(np.dot(u, jvp(fn, x, e, eps=eps)))
    return grad


def jacobian_fd(fn: ArrayFn, x: np.ndarray, *, eps: float = 1e-4) -> np.ndarray:
    x = _vec(x)
    y0 = _vec(fn(x))
    J = np.zeros((y0.size, x.size), dtype=np.float64)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = 1.0
        J[:, i] = jvp(fn, x, e, eps=eps)
    return J


def hessian_vector(fn: ArrayFn, x: np.ndarray, v: np.ndarray, *, eps: float = 1e-4) -> np.ndarray:
    """Second-order action: directional derivative of the gradient of a scalarized fn."""
    x = _vec(x)
    v = _vec(v)

    def scalar(z: np.ndarray) -> np.ndarray:
        y = _vec(fn(z))
        return np.array([float(np.sum(y))])

    g_plus = vjp(scalar, x + eps * v, np.array([1.0]), eps=eps)
    g_minus = vjp(scalar, x - eps * v, np.array([1.0]), eps=eps)
    return (g_plus - g_minus) / (2.0 * eps)


def differentiate(
    model: Any,
    *,
    source: str,
    target: str,
    prompt: str = "probe",
    method: str = "jacobian",
) -> dict[str, Any]:
    clean = model.trace(prompt)
    src = np.asarray(clean[source] if source in clean.states else clean.states[next(iter(clean.states))].value)
    # Map a source residual to the target site by replaying the array model when possible.
    width = int(np.asarray(src).reshape(-1).size)

    def fn(z: np.ndarray) -> np.ndarray:
        if hasattr(model, "replay_from"):
            return np.asarray(model.replay_from(source, z, prompt=prompt, target=target), dtype=np.float64)
        return np.asarray(clean[target] if target in getattr(clean, "states", {}) else clean.logits, dtype=np.float64)

    x = np.asarray(src, dtype=np.float64).reshape(-1)[:width]
    if method == "jvp":
        v = np.ones_like(x)
        value = jvp(fn, x, v)
        return {"method": "jvp", "source": source, "target": target, "value": value.tolist(), "norm": float(np.linalg.norm(value))}
    if method == "vjp":
        y = np.asarray(fn(x)).reshape(-1)
        value = vjp(fn, x, np.ones_like(y))
        return {"method": "vjp", "source": source, "target": target, "value": value.tolist(), "norm": float(np.linalg.norm(value))}
    if method == "hessian":
        value = hessian_vector(fn, x, np.ones_like(x))
        return {"method": "hessian", "source": source, "target": target, "value": value.tolist(), "norm": float(np.linalg.norm(value))}
    J = jacobian_fd(fn, x)
    return {
        "method": "jacobian",
        "source": source,
        "target": target,
        "shape": list(J.shape),
        "frobenius": float(np.linalg.norm(J)),
        "rank": int(np.linalg.matrix_rank(J, tol=1e-6)),
    }

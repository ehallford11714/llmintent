"""Production-style Live Activation Monitor Runtime (Undercurrent + GateWatch, Oct–Nov 2026).

References:
- "Undercurrent: Production-Grade Activation Probing for Live LLM Inference"
  (arXiv:2611.37983, Oct 22, 2026):
  Declarative extraction points, inline abort-before-token with timeout +
  fail-open / fail-closed fallback + consecutive-failure circuit breaker, and
  asynchronous bounded per-request queues with explicit overflow policies.
- "GateWatch: Low-Overhead LLM Monitoring with Boolean Circuits"
  (arXiv:2611.24619, Nov 18, 2026):
  Compact, interpretable Boolean logic circuits over a small budget of binarized
  sparse/linear features evaluated in O(1) via lookup tables.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np


@dataclass
class MonitorSignal:
    """Decision returned by a live activation probe on one token step."""

    point_name: str
    action: str  # continue | abort | flag
    score: float
    layer: int
    token_pos: int
    latency_ms: float = 0.0
    reason: str = ""
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_name": self.point_name,
            "action": self.action,
            "score": round(self.score, 4),
            "layer": self.layer,
            "token_pos": self.token_pos,
            "latency_ms": round(self.latency_ms, 3),
            "reason": self.reason,
            "fallback_used": self.fallback_used,
        }


@dataclass
class MonitorPointSpec:
    """Declarative extraction-point specification (Undercurrent YAML/dict schema)."""

    name: str
    layers: list[int]
    mode: str = "inline"  # inline | async
    timeout_ms: float | None = 25.0
    on_timeout: str = "fail_closed"  # fail_closed (abort) | fail_open (continue)
    circuit_breaker_threshold: int = 5
    queue_size: int = 64
    overflow_policy: str = "drop_newest"  # drop_newest | drop_oldest | block

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MonitorPointSpec":
        return cls(
            name=str(data["name"]),
            layers=[int(x) for x in data.get("layers", [0])],
            mode=str(data.get("mode", "inline")),
            timeout_ms=(
                float(data["timeout_ms"]) if data.get("timeout_ms") is not None else None
            ),
            on_timeout=str(data.get("on_timeout", "fail_closed")),
            circuit_breaker_threshold=int(data.get("circuit_breaker_threshold", 5)),
            queue_size=int(data.get("queue_size", 64)),
            overflow_policy=str(data.get("overflow_policy", "drop_newest")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "layers": list(self.layers),
            "mode": self.mode,
            "timeout_ms": self.timeout_ms,
            "on_timeout": self.on_timeout,
            "circuit_breaker_threshold": self.circuit_breaker_threshold,
            "queue_size": self.queue_size,
            "overflow_policy": self.overflow_policy,
        }


def load_monitor_specs(raw: str | Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> list[MonitorPointSpec]:
    """Load declarative monitor specs from a dict, list, JSON string, or YAML string."""
    if isinstance(raw, str):
        text = raw.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                import yaml  # type: ignore

                parsed = yaml.safe_load(text)
            except ImportError as exc:
                raise ValueError(
                    "Spec is not valid JSON and PyYAML is not installed; pass JSON or a Python dict."
                ) from exc
    else:
        parsed = raw

    if isinstance(parsed, Mapping):
        items = parsed.get("extraction_points") or parsed.get("monitors") or [parsed]
    else:
        items = list(parsed)
    return [MonitorPointSpec.from_dict(item) for item in items]


class BooleanCircuitMonitor:
    """GateWatch-style compact Boolean circuit over binarized features (arXiv:2611.24619).

    Compiles a small set of ``m`` feature directions (typically 2–6) and thresholds
    into an explicit ``2^m`` Boolean lookup table for O(1) runtime evaluation and
    transparent auditability.
    """

    def __init__(
        self,
        feature_vectors: np.ndarray,
        thresholds: Sequence[float],
        *,
        feature_names: Sequence[str] | None = None,
        rule: str = "AND",  # AND | OR | AT_LEAST_K | CUSTOM
        min_active: int = 2,
        negate_mask: Sequence[bool] | None = None,
        lookup_table: Sequence[bool] | None = None,
        name: str = "gatewatch_circuit",
        action_on_fire: str = "abort",
    ) -> None:
        vecs = np.asarray(feature_vectors, dtype=np.float64)
        if vecs.ndim == 1:
            vecs = vecs[None, :]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        self.feature_vectors = vecs / np.clip(norms, 1e-12, None)
        self.thresholds = np.asarray(thresholds, dtype=np.float64).reshape(-1)
        self.m = int(self.feature_vectors.shape[0])
        if self.thresholds.size != self.m:
            raise ValueError(f"Expected {self.m} thresholds, got {self.thresholds.size}")
        if self.m > 12:
            raise ValueError("BooleanCircuitMonitor lookup table supports up to 12 features")

        self.feature_names = (
            [str(x) for x in feature_names]
            if feature_names is not None
            else [f"f{i}" for i in range(self.m)]
        )
        self.negate_mask = (
            [bool(b) for b in negate_mask] if negate_mask is not None else [False] * self.m
        )
        self.rule = rule.upper()
        self.min_active = int(min_active)
        self.name = str(name)
        self.action_on_fire = str(action_on_fire)

        if lookup_table is not None:
            if len(lookup_table) != (1 << self.m):
                raise ValueError(f"lookup_table length must be {1 << self.m}")
            self.lookup_table = [bool(x) for x in lookup_table]
        else:
            self.lookup_table = self._compile_lut()

    def _compile_lut(self) -> list[bool]:
        lut: list[bool] = []
        for idx in range(1 << self.m):
            bits = [bool((idx >> i) & 1) for i in range(self.m)]
            eff = [(not b if neg else b) for b, neg in zip(bits, self.negate_mask)]
            if self.rule == "AND":
                val = all(eff)
            elif self.rule == "OR":
                val = any(eff)
            elif self.rule == "AT_LEAST_K":
                val = sum(eff) >= self.min_active
            else:
                raise ValueError(f"Unknown Boolean rule: {self.rule!r}")
            lut.append(bool(val))
        return lut

    def binarize(self, h: np.ndarray) -> tuple[int, list[bool], np.ndarray]:
        hv = np.asarray(h, dtype=np.float64).reshape(-1)
        projs = self.feature_vectors @ hv
        bits = [bool(p >= t) for p, t in zip(projs, self.thresholds)]
        mask = 0
        for i, b in enumerate(bits):
            if b:
                mask |= 1 << i
        return mask, bits, projs

    def evaluate(self, h: np.ndarray) -> tuple[bool, float, str]:
        mask, bits, projs = self.binarize(h)
        fired = self.lookup_table[mask]
        active = [nm for nm, b in zip(self.feature_names, bits) if b]
        score = float(np.mean(projs - self.thresholds))
        reason = f"rule={self.rule} active={active}"
        return fired, score, reason

    def __call__(self, h: np.ndarray, layer: int, token_pos: int) -> MonitorSignal:
        t0 = time.perf_counter()
        fired, score, reason = self.evaluate(h)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return MonitorSignal(
            point_name=self.name,
            action=self.action_on_fire if fired else "continue",
            score=score,
            layer=layer,
            token_pos=token_pos,
            latency_ms=elapsed,
            reason=reason,
        )

    def expression(self) -> str:
        terms = [
            (f"NOT {nm}" if neg else nm)
            for nm, neg in zip(self.feature_names, self.negate_mask)
        ]
        if self.rule == "AND":
            return " AND ".join(terms)
        if self.rule == "OR":
            return " OR ".join(terms)
        if self.rule == "AT_LEAST_K":
            return f"AT_LEAST_{self.min_active}({', '.join(terms)})"
        return f"LUT[{len(self.lookup_table)}]({', '.join(terms)})"


@dataclass
class _PointRuntime:
    spec: MonitorPointSpec
    probe_fn: Callable[[np.ndarray, int, int], MonitorSignal]
    consecutive_failures: int = 0
    breaker_open: bool = False
    calls: int = 0
    aborts: int = 0
    timeouts: int = 0
    errors: int = 0
    drops: int = 0
    total_latency_ms: float = 0.0
    async_queue: queue.Queue | None = None
    worker: threading.Thread | None = None
    stop_event: threading.Event | None = None


class LiveMonitorRouter:
    """Undercurrent-style inline & async activation monitor router (arXiv:2611.37983).

    - **Inline points**: run synchronously on the generation path; enforce ``timeout_ms``
      with ``fail_closed`` (abort) or ``fail_open`` (continue) fallbacks, and open a
      circuit breaker after ``circuit_breaker_threshold`` consecutive timeouts/errors.
    - **Async points**: enqueue onto bounded single-consumer queues with ``drop_newest``,
      ``drop_oldest``, or ``block`` overflow policies so observation adds zero blocking
      latency to token generation.
    """

    def __init__(
        self,
        *,
        max_workers: int = 4,
        sink: Callable[[MonitorSignal], None] | None = None,
    ) -> None:
        self._points: dict[str, _PointRuntime] = {}
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
        self._sink = sink
        self.signals_log: list[MonitorSignal] = []
        self._lock = threading.Lock()

    def register(
        self,
        spec: MonitorPointSpec,
        probe_fn: Callable[[np.ndarray, int, int], MonitorSignal],
    ) -> None:
        rt = _PointRuntime(spec=spec, probe_fn=probe_fn)
        if spec.mode == "async":
            q: queue.Queue = queue.Queue(maxsize=max(1, int(spec.queue_size)))
            stop = threading.Event()
            rt.async_queue = q
            rt.stop_event = stop
            worker = threading.Thread(
                target=self._async_consumer,
                args=(rt,),
                daemon=True,
                name=f"llmintent-monitor-{spec.name}",
            )
            rt.worker = worker
            worker.start()
        self._points[spec.name] = rt

    def _emit(self, sig: MonitorSignal) -> None:
        with self._lock:
            self.signals_log.append(sig)
        if self._sink is not None:
            self._sink(sig)

    def _async_consumer(self, rt: _PointRuntime) -> None:
        assert rt.async_queue is not None and rt.stop_event is not None
        while not rt.stop_event.is_set() or not rt.async_queue.empty():
            try:
                h, layer, token_pos = rt.async_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            try:
                sig = rt.probe_fn(h, layer, token_pos)
                sig.latency_ms = (time.perf_counter() - t0) * 1000.0
                rt.total_latency_ms += sig.latency_ms
                self._emit(sig)
            except Exception as exc:  # noqa: BLE001
                rt.errors += 1
                self._emit(
                    MonitorSignal(
                        point_name=rt.spec.name,
                        action="flag",
                        score=0.0,
                        layer=layer,
                        token_pos=token_pos,
                        reason=f"async probe error: {exc}",
                        fallback_used=True,
                    )
                )
            finally:
                rt.async_queue.task_done()

    def _run_inline(self, rt: _PointRuntime, h: np.ndarray, layer: int, token_pos: int) -> MonitorSignal:
        spec = rt.spec
        rt.calls += 1

        if rt.breaker_open:
            sig = MonitorSignal(
                point_name=spec.name,
                action="flag",
                score=0.0,
                layer=layer,
                token_pos=token_pos,
                reason="circuit_breaker_open",
                fallback_used=True,
            )
            self._emit(sig)
            return sig

        t0 = time.perf_counter()
        fallback_action = "abort" if spec.on_timeout == "fail_closed" else "continue"
        try:
            if spec.timeout_ms is not None and spec.timeout_ms > 0:
                fut = self._executor.submit(rt.probe_fn, h, layer, token_pos)
                sig = fut.result(timeout=spec.timeout_ms / 1000.0)
            else:
                sig = rt.probe_fn(h, layer, token_pos)
            sig.latency_ms = (time.perf_counter() - t0) * 1000.0
            rt.total_latency_ms += sig.latency_ms
            rt.consecutive_failures = 0
            if sig.action == "abort":
                rt.aborts += 1
            self._emit(sig)
            return sig
        except FuturesTimeoutError:
            rt.timeouts += 1
            rt.consecutive_failures += 1
            reason = f"timeout>{spec.timeout_ms}ms ({spec.on_timeout})"
        except Exception as exc:  # noqa: BLE001
            rt.errors += 1
            rt.consecutive_failures += 1
            reason = f"probe_error: {exc} ({spec.on_timeout})"

        if rt.consecutive_failures >= max(1, int(spec.circuit_breaker_threshold)):
            rt.breaker_open = True
            reason = f"{reason}; circuit_breaker_tripped"

        sig = MonitorSignal(
            point_name=spec.name,
            action=fallback_action,
            score=0.0,
            layer=layer,
            token_pos=token_pos,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            reason=reason,
            fallback_used=True,
        )
        if sig.action == "abort":
            rt.aborts += 1
        self._emit(sig)
        return sig

    def _enqueue_async(self, rt: _PointRuntime, h: np.ndarray, layer: int, token_pos: int) -> None:
        assert rt.async_queue is not None
        rt.calls += 1
        item = (np.asarray(h, dtype=np.float32).copy(), int(layer), int(token_pos))
        policy = rt.spec.overflow_policy
        if policy == "block":
            rt.async_queue.put(item)
            return
        try:
            rt.async_queue.put_nowait(item)
        except queue.Full:
            if policy == "drop_oldest":
                try:
                    rt.async_queue.get_nowait()
                    rt.async_queue.task_done()
                except queue.Empty:
                    pass
                rt.drops += 1
                try:
                    rt.async_queue.put_nowait(item)
                except queue.Full:
                    pass
            else:
                # drop_newest
                rt.drops += 1

    def route(self, h: np.ndarray, *, layer: int, token_pos: int) -> list[MonitorSignal]:
        """Route one ``(layer, token_pos)`` activation to all matching points.

        Returns the list of synchronous inline ``MonitorSignal`` objects (if any
        has ``action == "abort"``, caller should halt token release immediately).
        """
        inline_signals: list[MonitorSignal] = []
        for rt in self._points.values():
            if layer not in rt.spec.layers:
                continue
            if rt.spec.mode == "inline":
                inline_signals.append(self._run_inline(rt, h, layer, token_pos))
            else:
                self._enqueue_async(rt, h, layer, token_pos)
        return inline_signals

    def should_abort(self, signals: Sequence[MonitorSignal]) -> bool:
        return any(s.action == "abort" for s in signals)

    def flush(self, timeout: float = 2.0) -> None:
        deadline = time.perf_counter() + float(timeout)
        for rt in self._points.values():
            if rt.async_queue is not None:
                while not rt.async_queue.empty() and time.perf_counter() < deadline:
                    time.sleep(0.005)

    def metrics(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, rt in self._points.items():
            out[name] = {
                "mode": rt.spec.mode,
                "calls": rt.calls,
                "aborts": rt.aborts,
                "timeouts": rt.timeouts,
                "errors": rt.errors,
                "drops": rt.drops,
                "breaker_open": rt.breaker_open,
                "avg_latency_ms": round(rt.total_latency_ms / max(rt.calls, 1), 3),
                "queue_depth": rt.async_queue.qsize() if rt.async_queue is not None else 0,
            }
        return out

    def close(self) -> None:
        for rt in self._points.values():
            if rt.stop_event is not None:
                rt.stop_event.set()
            if rt.worker is not None:
                rt.worker.join(timeout=1.0)
        self._executor.shutdown(wait=False)


__all__ = [
    "BooleanCircuitMonitor",
    "LiveMonitorRouter",
    "MonitorPointSpec",
    "MonitorSignal",
    "load_monitor_specs",
]

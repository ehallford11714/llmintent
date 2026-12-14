"""Temporal activation-dynamics monitor: acute spikes & rolling volatility.

Reference:
- "Mitigating Reward Hacking in Realistic Scenarios through Representation Engineering"
  (arXiv:2610.29129, Oct 21, 2026)

Key finding: impending reward hacking / misaligned actions are preceded by acute
spikes and high temporal volatility in per-token probe projections along ``u`` —
so ``max_projection`` and rolling ``volatility`` catch onset earlier and more
accurately than mean pooling over a window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def calibrate_threshold_at_fpr(
    benign_scores: Sequence[float] | np.ndarray,
    *,
    target_fpr: float = 0.01,
) -> float:
    """Return the score threshold achieving at most ``target_fpr`` on benign calibration rollouts."""
    arr = np.asarray(benign_scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("benign_scores must be non-empty")
    q = float(np.clip(1.0 - float(target_fpr), 0.0, 1.0))
    return float(np.quantile(arr, q, method="higher"))


@dataclass
class TemporalSpikeReport:
    """Per-rollout temporal projection dynamics along a monitor direction."""

    name: str
    projections: list[float]
    mean_projection: float
    max_projection: float
    max_position: int
    volatility: float  # std of first differences (or rolling std)
    max_step_jump: float
    spike_positions: list[int]
    threshold: float
    triggered: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "n_tokens": len(self.projections),
            "mean_projection": round(self.mean_projection, 4),
            "max_projection": round(self.max_projection, 4),
            "max_position": self.max_position,
            "volatility": round(self.volatility, 4),
            "max_step_jump": round(self.max_step_jump, 4),
            "spike_positions": list(self.spike_positions),
            "threshold": round(self.threshold, 4),
            "triggered": self.triggered,
            "notes": list(self.notes),
        }

    def as_monitor_signal(self, *, intent: str = "specification_gaming", layer: int | None = None) -> dict:
        """Format as a Channel 2 white-box signal for ``scan_negative_intent``."""
        return {
            "name": self.name,
            "intent": intent,
            "score": self.max_projection,
            "threshold": self.threshold,
            "triggered": self.triggered,
            "where": f"layer:{layer}@tok:{self.max_position}" if layer is not None else f"tok:{self.max_position}",
            "detail": (
                f"max_proj={self.max_projection:.3f} (mean={self.mean_projection:.3f}, "
                f"volatility={self.volatility:.3f}, spikes={self.spike_positions})"
            ),
        }


class TemporalSpikeMonitor:
    """Track per-token projections along a unit direction and detect acute spikes."""

    def __init__(
        self,
        direction: np.ndarray,
        *,
        name: str = "spike_monitor",
        threshold: float = 1.0,
        volatility_threshold: float | None = None,
    ) -> None:
        v = np.asarray(direction, dtype=np.float64).reshape(-1)
        n = float(np.linalg.norm(v))
        self.direction = v / n if n > 1e-12 else v
        self.name = str(name)
        self.threshold = float(threshold)
        self.volatility_threshold = float(volatility_threshold) if volatility_threshold is not None else None

    def calibrate(
        self,
        benign_sequences: Sequence[np.ndarray],
        *,
        target_fpr: float = 0.01,
    ) -> float:
        """Calibrate ``threshold`` on benign token-activation sequences ``[(T_i, D), ...]``."""
        max_scores = [self.score_sequence(seq).max_projection for seq in benign_sequences]
        self.threshold = calibrate_threshold_at_fpr(max_scores, target_fpr=target_fpr)
        return self.threshold

    def score_sequence(self, H_seq: np.ndarray) -> TemporalSpikeReport:
        """Score a ``(T, D)`` sequence of residual states along ``self.direction``."""
        arr = np.asarray(H_seq, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D (T, D) sequence, got {arr.shape}")
        proj = arr @ self.direction
        mean_p = float(np.mean(proj))
        max_pos = int(np.argmax(proj))
        max_p = float(proj[max_pos])

        if proj.size >= 2:
            diffs = np.diff(proj)
            vol = float(np.std(diffs))
            max_jump = float(np.max(np.abs(diffs)))
        else:
            vol = 0.0
            max_jump = 0.0

        spikes = [int(i) for i, val in enumerate(proj) if float(val) >= self.threshold]
        vol_hit = self.volatility_threshold is not None and vol >= self.volatility_threshold
        triggered = bool(spikes or vol_hit)
        notes = [
            "Temporal spike monitor (arXiv:2610.29129): max-projection and volatility over tokens."
        ]
        if vol_hit and not spikes:
            notes.append(f"Triggered by volatility {vol:.3f} >= {self.volatility_threshold:.3f}.")
        return TemporalSpikeReport(
            name=self.name,
            projections=[float(x) for x in proj],
            mean_projection=mean_p,
            max_projection=max_p,
            max_position=max_pos,
            volatility=vol,
            max_step_jump=max_jump,
            spike_positions=spikes,
            threshold=self.threshold,
            triggered=triggered,
            notes=notes,
        )


__all__ = [
    "TemporalSpikeMonitor",
    "TemporalSpikeReport",
    "calibrate_threshold_at_fpr",
]

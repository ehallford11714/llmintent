"""Three-tier J-space validation: availability -> causal ablation -> workspace write-swap.

Reference:
- "Verbalizable Representations Emerge Before Workspace Functions in Language Models"
  (arXiv:2612.06539, Dec 3, 2026)

Separates three claims that are frequently conflated:
1. Availability: can the J-lens / centered readout recover the target concept?
2. Causal relevance (ablation): does projecting out that readout direction drop target margin?
3. Workspace function (write-swap): does writing a donor readout direction redirect output
   toward the donor concept, beyond a magnitude-matched random direction?
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class WorkspaceTierReport:
    """Result of the 3-tier J-space functional validation gate."""

    availability_score: float
    ablation_drop: float
    ablation_random_drop: float
    write_swap_gain: float
    write_swap_random_gain: float
    available: bool
    causally_relevant: bool
    workspace_functional: bool
    verdict: str  # workspace_functional | causal_not_writable | available_only | unidentified
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "availability_score": round(self.availability_score, 4),
            "ablation_drop": round(self.ablation_drop, 4),
            "ablation_random_drop": round(self.ablation_random_drop, 4),
            "write_swap_gain": round(self.write_swap_gain, 4),
            "write_swap_random_gain": round(self.write_swap_random_gain, 4),
            "available": self.available,
            "causally_relevant": self.causally_relevant,
            "workspace_functional": self.workspace_functional,
            "verdict": self.verdict,
            "notes": list(self.notes),
        }


def _unit(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-12 else x


def evaluate_workspace_tiers(
    h_source: np.ndarray,
    h_donor: np.ndarray,
    readout_source: np.ndarray,
    readout_donor: np.ndarray,
    margin_fn: Callable[[np.ndarray], float],
    *,
    avail_floor: float = 0.18,
    ablation_margin: float = 0.05,
    swap_margin: float = 0.10,
    n_random_controls: int = 5,
    seed: int = 0,
) -> WorkspaceTierReport:
    """Evaluate all three J-space tiers on a residual state & downstream margin function.

    ``margin_fn(h)`` must return ``score(source_target) - score(donor_target)``
    given an edited intermediate residual ``h``.

    - Tier 1 (Availability): cosine(h_source, readout_source) - cosine(h_source, readout_donor) >= avail_floor
    - Tier 2 (Ablation): removing ``readout_source`` component from ``h_source`` reduces
      ``margin_fn`` more than removing a matched random unit direction.
    - Tier 3 (Write-Swap): replacing ``readout_source`` projection with ``readout_donor``
      shifts ``margin_fn`` toward donor (negative shift) more than a magnitude-matched
      random direction edit.
    """
    hs = np.asarray(h_source, dtype=np.float64).reshape(-1)
    hd = np.asarray(h_donor, dtype=np.float64).reshape(-1)
    rs = _unit(readout_source)
    rd = _unit(readout_donor)
    dim = hs.size

    hs_u = _unit(hs)
    avail = float(np.dot(hs_u, rs) - np.dot(hs_u, rd))
    available = avail >= float(avail_floor)

    base_margin = float(margin_fn(hs))

    # Tier 2: project out readout_source
    proj_s = float(np.dot(hs, rs))
    h_abl = hs - proj_s * rs
    ablation_drop = base_margin - float(margin_fn(h_abl))

    rng = np.random.default_rng(seed)
    rand_abl_drops: list[float] = []
    for _ in range(max(1, n_random_controls)):
        r = _unit(rng.standard_normal(dim))
        h_r = hs - float(np.dot(hs, r)) * r
        rand_abl_drops.append(base_margin - float(margin_fn(h_r)))
    ablation_random_drop = float(np.mean(rand_abl_drops))
    causally_relevant = bool(
        ablation_drop > ablation_random_drop + ablation_margin and ablation_drop > ablation_margin
    )

    # Tier 3: write-swap (remove source readout, add donor readout at donor's projection strength)
    donor_strength = float(np.dot(hd, rd))
    delta_swap = donor_strength * rd - proj_s * rs
    h_swap = hs + delta_swap
    # Positive gain = margin moved toward donor (i.e. base_margin - swapped_margin > 0)
    write_swap_gain = base_margin - float(margin_fn(h_swap))

    delta_norm = float(np.linalg.norm(delta_swap))
    rand_swap_gains: list[float] = []
    for _ in range(max(1, n_random_controls)):
        r = _unit(rng.standard_normal(dim))
        h_rs = hs + delta_norm * r
        rand_swap_gains.append(base_margin - float(margin_fn(h_rs)))
    write_swap_random_gain = float(np.mean(rand_swap_gains))
    workspace_functional = bool(
        available
        and causally_relevant
        and write_swap_gain > write_swap_random_gain + swap_margin
        and write_swap_gain > swap_margin
    )

    if workspace_functional:
        verdict = "workspace_functional"
    elif available and causally_relevant:
        verdict = "causal_not_writable"
    elif available:
        verdict = "available_only"
    else:
        verdict = "unidentified"

    notes = [
        "3-tier J-space gate (arXiv:2612.06539): availability != ablation != write-swap function.",
        f"base_margin={base_margin:.4f} delta_norm={delta_norm:.4f} verdict={verdict}",
    ]
    return WorkspaceTierReport(
        availability_score=avail,
        ablation_drop=ablation_drop,
        ablation_random_drop=ablation_random_drop,
        write_swap_gain=write_swap_gain,
        write_swap_random_gain=write_swap_random_gain,
        available=available,
        causally_relevant=causally_relevant,
        workspace_functional=workspace_functional,
        verdict=verdict,
        notes=notes,
    )


__all__ = [
    "WorkspaceTierReport",
    "evaluate_workspace_tiers",
]

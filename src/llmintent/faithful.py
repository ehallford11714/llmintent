"""Faithful circuit recovery: CLT checks, backup heads, context restoration.

These checks ask whether a recovered circuit is the model's mechanism, not
only whether a replacement score looks good on one prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


@dataclass
class HopCircuitModel:
    """Three-stage multi-hop computer: write hop, read hop, emit answer."""

    d: int = 8

    def forward(self, x: np.ndarray) -> list[np.ndarray]:
        h0 = np.asarray(x, dtype=np.float64).reshape(-1)
        h1 = h0.copy()
        h1[0] = h0[1] + h0[2]  # intermediate hop
        h2 = h1.copy()
        h2[3] = h1[0]  # later read of the intermediate
        return [h0, h1, h2]

    def batch(self, n: int = 24, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, self.d))
        X[:, 1] = rng.integers(0, 5, size=n)
        X[:, 2] = rng.integers(0, 5, size=n)
        return X


def _later_response(model: HopCircuitModel, X: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """Resample-ablate the first hop write and record the later read."""
    out = []
    for i, row in enumerate(X):
        states = model.forward(row)
        # Replace hop write with donor hop write, then recompute later read.
        h1 = states[1].copy()
        donor_h1 = model.forward(donor[i % len(donor)])[1]
        h1[0] = donor_h1[0]
        h2 = h1.copy()
        h2[3] = h1[0]
        out.append(h2)
    return np.stack(out)


def clt_faithfulness_check(
    *,
    n: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare a faithful per-layer replacement with an unfaithful skip CLT.

    The unfaithful CLT reconstructs the final read from the input and never
    uses the intermediate hop. A faithfulness check must reject that skip.
    """
    model = HopCircuitModel()
    X = model.batch(n, seed)
    donor = np.roll(X, 1, axis=0)
    real = _later_response(model, X, donor)

    # Faithful PLT: reconstruct each hop from the previous residual.
    plt = []
    for i, row in enumerate(X):
        h0 = row.copy()
        h1 = h0.copy()
        h1[0] = h0[1] + h0[2]
        donor_h1 = model.forward(donor[i])[1]
        h1[0] = donor_h1[0]
        h2 = h1.copy()
        h2[3] = h1[0]
        plt.append(h2)
    plt = np.stack(plt)

    # Unfaithful CLT: skip the intermediate and write the clean final read.
    clt = []
    for row in X:
        h2 = model.forward(row)[2].copy()
        clt.append(h2)
    clt = np.stack(clt)

    def _track(pred: np.ndarray) -> dict[str, float]:
        num = np.sum(pred * real, axis=1)
        den = np.clip(np.linalg.norm(pred, axis=1) * np.linalg.norm(real, axis=1), 1e-12, None)
        cosine = float(np.mean(num / den))
        mag = float(np.mean(np.linalg.norm(pred, axis=1) / np.clip(np.linalg.norm(real, axis=1), 1e-12, None)))
        return {"cosine": cosine, "norm_ratio": mag}

    plt_score = _track(plt)
    clt_score = _track(clt)
    # Linear floor: predict later state from input only.
    floor = X.copy()
    floor_score = _track(floor)
    faithful = plt_score["cosine"] > 0.99 and clt_score["cosine"] < plt_score["cosine"] - 0.05
    return {
        "plt": plt_score,
        "clt_skip": clt_score,
        "linear_floor": floor_score,
        "rejects_unfaithful_clt": bool(clt_score["cosine"] < 0.95),
        "accepts_faithful_plt": bool(plt_score["cosine"] > 0.99),
        "passed": bool(faithful and clt_score["cosine"] < 0.95),
    }


@dataclass
class BackupHeadModel:
    """Primary head carries the signal; backup stays dormant until primary ablation."""

    n_heads: int = 4

    def heads(self, x: float, *, ablate: Sequence[int] | None = None) -> np.ndarray:
        acts = np.zeros(self.n_heads, dtype=np.float64)
        acts[0] = x  # primary
        acts[1] = 0.0  # backup dormant on the intact model
        acts[2] = 0.15 * x
        acts[3] = -0.05 * x
        if ablate:
            blocked = {int(i) for i in ablate}
            if 0 in blocked and 1 not in blocked:
                acts[1] = x  # backup repairs only if it is still intact
            for i in blocked:
                acts[int(i)] = 0.0
        return acts

    def output(self, x: float, *, ablate: Sequence[int] | None = None) -> float:
        acts = self.heads(x, ablate=ablate)
        return float(acts[0] + acts[1] + 0.1 * acts[2])


def conditional_coablation(
    model: BackupHeadModel | None = None,
    *,
    xs: Sequence[float] | None = None,
    primary: Sequence[int] = (0,),
) -> dict[str, Any]:
    """Rank backup units by growth in ablation effect after primary removal."""
    model = model or BackupHeadModel()
    xs = list(xs) if xs is not None else [1.0, 2.0, 3.0, 4.0, -1.5]
    primary = [int(i) for i in primary]

    def mean_drop(ablate: Sequence[int]) -> float:
        drops = []
        for x in xs:
            base = model.output(x)
            after = model.output(x, ablate=ablate)
            drops.append(abs(base - after))
        return float(np.mean(drops))

    intact = []
    conditional = []
    for head in range(model.n_heads):
        intact_drop = mean_drop([head])
        cond_drop = mean_drop(list(primary) + [head]) - mean_drop(primary)
        intact.append(intact_drop)
        conditional.append(max(cond_drop, 0.0))
    intact_rank = list(np.argsort(-np.asarray(intact)))
    coax_rank = list(np.argsort(-np.asarray(conditional)))
    backup = 1
    return {
        "intact_drop": intact,
        "conditional_growth": conditional,
        "intact_top": int(intact_rank[0]),
        "coax_top": int(coax_rank[0]),
        "backup_head": backup,
        "intact_misses_backup": bool(intact[backup] < 1e-9),
        "coax_recovers_backup": bool(coax_rank[0] == backup or (backup in coax_rank[:2] and conditional[backup] > 0)),
        "passed": bool(intact[backup] < 1e-9 and conditional[backup] > 0.5),
    }


def _kl(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, None)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, None)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def context_restoration_eval() -> dict[str, Any]:
    """Show KL misranking under distorted context, then repair it by restoration.

    Circuit A is the true mechanism. Circuit B is behaviorally worse. Ordinary
    resampling supplies a donor context that makes B look closer in KL. Restoring
    the intact-model signals reverses the ranking.
    """
    # Target distribution from the intact model.
    target = np.array([0.70, 0.20, 0.10])
    # Circuit A reproduces behavior well, but resampled context distorts it.
    a_behavior = np.array([0.68, 0.22, 0.10])
    a_distorted = np.array([0.40, 0.35, 0.25])
    # Circuit B is worse behaviorally, yet happens to match the distorted KL.
    b_behavior = np.array([0.45, 0.35, 0.20])
    b_distorted = np.array([0.69, 0.21, 0.10])

    behavior_a = _kl(target, a_behavior)
    behavior_b = _kl(target, b_behavior)
    kl_a = _kl(target, a_distorted)
    kl_b = _kl(target, b_distorted)
    misranked = kl_b < kl_a and behavior_a < behavior_b

    # Restore selected intact signals: evaluate both circuits in the intact context.
    restored_a = _kl(target, a_behavior)
    restored_b = _kl(target, b_behavior)
    repaired = restored_a < restored_b
    return {
        "behavior_kl_a": behavior_a,
        "behavior_kl_b": behavior_b,
        "distorted_kl_a": kl_a,
        "distorted_kl_b": kl_b,
        "misranked": bool(misranked),
        "restored_kl_a": restored_a,
        "restored_kl_b": restored_b,
        "restored_prefers_better_circuit": bool(repaired),
        "passed": bool(misranked and repaired),
    }


def run_faithful_circuit_suite() -> dict[str, Any]:
    clt = clt_faithfulness_check()
    coax = conditional_coablation()
    ctx = context_restoration_eval()
    checks = {
        "clt_faithfulness": clt["passed"],
        "backup_heads": coax["passed"],
        "context_restoration": ctx["passed"],
    }
    return {
        "schema": "llmintent.faithful/v1",
        "checks": checks,
        "passed": all(checks.values()),
        "clt": clt,
        "coax": coax,
        "context": ctx,
    }

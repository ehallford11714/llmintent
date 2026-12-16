"""Three-tier J-space validation: availability -> ablation -> donor-specific writing.

A joint source-removal/donor-write contrast is not evidence of writing by itself.
Compare writes on the SAME ablated source state, including matched null writes.
The gate is a local intervention diagnostic, not proof of a global workspace.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from itertools import islice

import numpy as np


@dataclass
class ControlSummary:
    """Conditional reference distribution for a fixed source/donor pair.

    The reference interval describes random controls, not uncertainty across
    prompts. The bootstrap interval estimates the excess over the control mean,
    conditional on the fixed observed effect and the sampled null ensemble.
    The tail probability is a finite-sample, margin-adjusted reference rank;
    it is a randomization p-value only under the corresponding exchangeable
    random-direction null.
    """

    n: int
    mean: float
    std: float
    reference_interval: tuple[float, float]
    observed_minus_mean: float
    excess_mean_ci: tuple[float, float]
    tail_probability: float
    confidence_level: float
    practical_margin: float


@dataclass
class WorkspaceTierReport:
    """Three-tier gate; legacy fields retain their original meanings."""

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

    # New fields are appended for compatibility with positional construction.
    base_margin: float | None = None
    ablated_margin: float | None = None
    swapped_margin: float | None = None
    donor_availability_score: float | None = None
    donor_strength: float | None = None
    independent_donor_norm: float | None = None
    donor_incremental_gain: float | None = None
    donor_only_gain: float | None = None
    source_restore_gain: float | None = None
    reversed_donor_gain: float | None = None
    wrong_donor_gains: list[float] = field(default_factory=list)
    matched_ablation_controls: ControlSummary | None = None
    matched_donor_controls: ControlSummary | None = None
    margin_flipped: bool = False
    donor_score_increment: float | None = None
    donor_score_reversed_gain: float | None = None
    donor_score_wrong_gains: list[float] = field(default_factory=list)
    donor_score_controls: ControlSummary | None = None
    donor_score_verified: bool | None = None  # None = not measured
    evidence_scope: str = "legacy_unvalidated"
    relative_write_supported: bool = False
    workspace_donor_confirmed: bool = False
    require_donor_score: bool = False
    seed: int | None = None
    n_random_controls: int | None = None
    n_bootstrap: int | None = None
    random_control_resolution_sufficient: bool = False
    failed_checks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        result = asdict(self)
        # Maintain the original display precision for the five legacy metrics.
        for key in ("availability_score", "ablation_drop", "ablation_random_drop",
                    "write_swap_gain", "write_swap_random_gain"):
            result[key] = round(result[key], 4)
        return result


def _vector(value: np.ndarray, name: str, dim: int | None = None) -> np.ndarray:
    x = np.asarray(value, dtype=np.float64).reshape(-1)
    if not x.size or (dim is not None and x.size != dim) or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be finite, nonempty and match source dimension")
    if not np.isfinite(np.linalg.norm(x)):
        raise ValueError(f"{name} norm must be finite")
    return x


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros_like(v)


def _readout(v: np.ndarray, name: str, dim: int) -> np.ndarray:
    u = _unit(_vector(v, name, dim))
    if not np.any(u):
        raise ValueError(f"{name} must have nonzero norm")
    return u


def _score(fn: Callable[[np.ndarray], float], h: np.ndarray) -> float:
    # Isolate caller mutation; never silently turn invalid scores into verdicts.
    if not np.all(np.isfinite(h)):
        raise ValueError("intervention state must be finite")
    value = float(fn(h.copy()))
    if not np.isfinite(value):
        raise ValueError("score callback must return a finite scalar")
    return value


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _reference_interval(values: np.ndarray, alpha: float) -> tuple[float, float]:
    lo, hi = np.quantile(values, (alpha / 2, 1 - alpha / 2))
    return float(lo), float(hi)


def _bootstrap_means(values: np.ndarray, rng: np.random.Generator, n_bootstrap: int) -> np.ndarray:
    # Bound temporary memory even when many random controls or cases are used.
    out = np.empty(n_bootstrap)
    chunk = max(1, min(256, 1_000_000 // len(values)))
    for start in range(0, n_bootstrap, chunk):
        size = min(chunk, n_bootstrap - start)
        idx = rng.integers(len(values), size=(size, len(values)))
        out[start:start + size] = values[idx].mean(axis=1)
    return out


def _control_summary(
    observed: float, controls: list[float], margin: float, alpha: float,
    rng: np.random.Generator, n_bootstrap: int,
) -> ControlSummary:
    values = np.asarray(controls, dtype=np.float64)
    if not np.isfinite(observed) or not np.all(np.isfinite(values)):
        raise ValueError("intervention effects must be finite")
    n = len(values)
    boot = observed - _bootstrap_means(values, rng, n_bootstrap)
    # Count ties against the candidate. Adding 1 prevents spurious zero p-values.
    tail = (1 + np.count_nonzero(values >= observed - margin)) / (n + 1)
    mean = float(values.mean())
    return ControlSummary(
        n=n, mean=mean, std=float(values.std(ddof=1)) if n > 1 else 0.0,
        reference_interval=_reference_interval(values, alpha),
        observed_minus_mean=float(observed - mean),
        excess_mean_ci=_reference_interval(boot, alpha),
        tail_probability=float(tail), confidence_level=1 - alpha, practical_margin=margin,
    )


def _beats_controls(summary: ControlSummary | None, alpha: float) -> bool:
    return bool(summary is not None
                and summary.tail_probability <= alpha
                and summary.excess_mean_ci[0] > summary.practical_margin)


def _random_unit(rng: np.random.Generator, dim: int) -> np.ndarray:
    while True:
        u = _unit(rng.standard_normal(dim))
        if np.any(u):
            return u


def _orthogonal_unit(direction: np.ndarray, source: np.ndarray) -> np.ndarray:
    return _unit(direction - float(direction @ source) * source)


@dataclass
class _Scores:
    """Scalar results for one kind of intervention, in generation order."""

    needs_donor: bool = False
    margins: list[float] = field(default_factory=list)
    donors: list[float] = field(default_factory=list)


_Interventions = Iterator[tuple[_Scores, np.ndarray]]


def _score_scalar(
    states: _Interventions,
    margin_fn: Callable[[np.ndarray], float],
    donor_score_fn: Callable[[np.ndarray], float] | None,
) -> None:
    for group, h in states:
        group.margins.append(_score(margin_fn, h))
        if group.needs_donor and donor_score_fn is not None:
            group.donors.append(_score(donor_score_fn, h))


def _score_batched(
    states: _Interventions,
    score_batch: Callable[[np.ndarray], np.ndarray],
    batch_size: int,
) -> None:
    # A chunk may span control families. Only the scalar scores are retained.
    while chunk := list(islice(states, batch_size)):
        x = np.stack([h for _, h in chunk])
        if not np.all(np.isfinite(x)):
            raise ValueError("intervention state must be finite")
        scores = np.asarray(score_batch(x))
        if scores.shape != (len(chunk), 2) or scores.dtype.kind not in "iuf":
            raise ValueError("score_batch must return real scores of shape (batch, 2)")
        with np.errstate(over="ignore", invalid="ignore"):
            scores = scores.astype(np.float64, copy=False)
            margins = scores[:, 0] - scores[:, 1]
        if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(margins)):
            raise ValueError("score_batch must return finite scores and margins")
        for (group, _), margin, donor in zip(chunk, margins, scores[:, 1]):
            group.margins.append(float(margin))
            if group.needs_donor:
                group.donors.append(float(donor))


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
    n_random_controls: int = 99,
    seed: int = 0,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    negative_donor_readouts: Sequence[np.ndarray] = (),
    donor_score_fn: Callable[[np.ndarray], float] | None = None,
    donor_score_margin: float | None = None,
    require_donor_score: bool = False,
) -> WorkspaceTierReport:
    """Evaluate a pre-specified pair with deterministic downstream callbacks.

    margin_fn(h) = score(source_target) - score(donor_target), higher is source.
    All callbacks must evaluate the same downstream context and intervention
    site with fixed model state (e.g. eval mode, no dropout or changing KV cache).

    Tier 1: source readout contrast, with donor alignment also checked for Tier 3.
    Tier 2: old random-projection comparison plus norm-matched random removal
    controls (the latter need not themselves be exact projection ablations).
    Tier 3: keep the original joint edit, but require a practically positive
    incremental change relative to ablation alone. Null writes start from that
    exact same ablated state and match both the donor write norm and its source-
    axis component; the independent component is randomized in the orthogonal
    complement. Also compare a reversed independent donor write and any supplied
    wrong-concept readouts (projected and norm-matched the same way). Collinear
    readouts cannot establish directional specificity and fail this gate.

    If donor_score_fn is supplied (higher = more donor-target evidence), its
    increase must independently beat zero, matched random, reversed and wrong
    writes. Without it, a pass is explicitly relative-margin evidence only:
    it cannot establish an absolute increase in donor-target score.
    donor_score_margin defaults to swap_margin; calibrate it in score units.
    Set require_donor_score=True to make the legacy workspace_functional
    verdict fail closed when a separate donor score is absent. For research
    claims always inspect workspace_donor_confirmed, which requires both the
    relative gate and the absolute donor-target score gate regardless of mode.

    Default controls increased from 5 to 99. With 5 draws, a 5% reference
    rank is impossible; inadequate control resolution fails closed. The
    bootstrap here concerns control sampling, not generalization over prompts.
    Pre-register directions/thresholds, correct or hold out layer searches,
    and aggregate independently sampled prompt pairs separately.
    """
    return _evaluate_workspace(
        h_source, h_donor, readout_source, readout_donor,
        score_states=lambda states: _score_scalar(states, margin_fn, donor_score_fn),
        measure_donor=donor_score_fn is not None, require_donor_score=require_donor_score,
        avail_floor=avail_floor, ablation_margin=ablation_margin, swap_margin=swap_margin,
        n_random_controls=n_random_controls, seed=seed, alpha=alpha, n_bootstrap=n_bootstrap,
        negative_donor_readouts=negative_donor_readouts, donor_score_margin=donor_score_margin,
    )


def evaluate_workspace_batch(
    h_source: np.ndarray,
    h_donor: np.ndarray,
    readout_source: np.ndarray,
    readout_donor: np.ndarray,
    score_batch: Callable[[np.ndarray], np.ndarray],
    *,
    batch_size: int = 16,
    avail_floor: float = 0.18,
    ablation_margin: float = 0.05,
    swap_margin: float = 0.10,
    n_random_controls: int = 99,
    seed: int = 0,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    negative_donor_readouts: Sequence[np.ndarray] = (),
    donor_score_margin: float | None = None,
    require_donor_score: bool = True,
) -> WorkspaceTierReport:
    """Run the same three-tier test with batched, paired downstream scores.

    For one source/donor pair, score_batch receives a float64 NumPy array
    of shape (batch, hidden_dim). It must return finite scores of shape
    (batch, 2) in input order, with source target first and donor target
    second. Each row must use the same fixed source context independently.
    Both the source-minus-donor margin and the separate donor score are
    computed from this one call. A failed donor-score test always blocks a
    pass, even when require_donor_score=False, as for evaluate_workspace_tiers
    with donor_score_fn supplied.

    Interventions stream in chunks of at most batch_size, including across
    different control families. A nondegenerate pair with n random controls
    and k wrong readouts scores 4*n + 5 + k rows. If there is no independent
    donor direction, the n matched donor controls are skipped and the write
    test fails. Thresholds, reference distributions and interpretation are
    as in evaluate_workspace_tiers.
    """
    batch_size = _positive_int(batch_size, "batch_size")
    return _evaluate_workspace(
        h_source, h_donor, readout_source, readout_donor,
        score_states=lambda states: _score_batched(states, score_batch, batch_size),
        measure_donor=True, require_donor_score=require_donor_score,
        avail_floor=avail_floor, ablation_margin=ablation_margin, swap_margin=swap_margin,
        n_random_controls=n_random_controls, seed=seed, alpha=alpha, n_bootstrap=n_bootstrap,
        negative_donor_readouts=negative_donor_readouts, donor_score_margin=donor_score_margin,
    )


def _evaluate_workspace(
    h_source: np.ndarray,
    h_donor: np.ndarray,
    readout_source: np.ndarray,
    readout_donor: np.ndarray,
    *,
    score_states: Callable[[_Interventions], None],
    measure_donor: bool,
    require_donor_score: bool,
    avail_floor: float,
    ablation_margin: float,
    swap_margin: float,
    n_random_controls: int,
    seed: int,
    alpha: float,
    n_bootstrap: int,
    negative_donor_readouts: Sequence[np.ndarray],
    donor_score_margin: float | None,
) -> WorkspaceTierReport:
    n = _positive_int(n_random_controls, "n_random_controls")
    n_bootstrap = _positive_int(n_bootstrap, "n_bootstrap")
    if n_bootstrap < 200:
        raise ValueError("n_bootstrap must be at least 200 for interval estimation")
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    avail_floor, ablation_margin, swap_margin = map(float, (avail_floor, ablation_margin, swap_margin))
    donor_score_margin = swap_margin if donor_score_margin is None else float(donor_score_margin)
    if not all(np.isfinite(x) and x >= 0 for x in
               (avail_floor, ablation_margin, swap_margin, donor_score_margin)):
        raise ValueError("thresholds must be finite and nonnegative")
    if avail_floor > 2:
        raise ValueError("avail_floor cannot exceed the maximum cosine contrast (2)")

    hs = _vector(h_source, "h_source")
    dim = hs.size
    hd = _vector(h_donor, "h_donor", dim)
    rs = _readout(readout_source, "readout_source", dim)
    rd = _readout(readout_donor, "readout_donor", dim)
    wrong_units = [_orthogonal_unit(_readout(x, "negative_donor_readout", dim), rs)
                   for x in negative_donor_readouts]
    if any(not np.any(x) for x in wrong_units):
        raise ValueError("negative donor readout needs a nonzero source-orthogonal component")

    avail = float(_unit(hs) @ rs - _unit(hs) @ rd)
    donor_avail = float(_unit(hd) @ rd - _unit(hd) @ rs)
    available = bool(avail >= avail_floor and np.linalg.norm(hs) > 1e-12)

    # Legacy RNG order is retained for the two historical control means.
    rng = np.random.default_rng(seed)
    control_rng, bootstrap_rng = [np.random.default_rng(s)
                                  for s in np.random.SeedSequence(seed).spawn(2)]
    resolution_ok = 1 / (n + 1) <= alpha

    proj_s = float(hs @ rs)
    h_abl = hs - proj_s * rs
    donor_strength = float(hd @ rd)
    write = donor_strength * rd
    delta_norm = float(np.linalg.norm(write - proj_s * rs))
    parallel = float(write @ rs) * rs
    perpendicular = write - parallel
    orth_norm = float(np.linalg.norm(perpendicular))
    independent = bool(dim > 1 and orth_norm > 1e-12 * max(1.0, float(np.linalg.norm(write))))

    baseline, donor_only = _Scores(), _Scores()
    random_abl, matched_abl, random_swap = _Scores(), _Scores(), _Scores()
    ablated = _Scores(needs_donor=True)
    swap = _Scores(needs_donor=True)
    reverse = _Scores(needs_donor=True)
    wrong = _Scores(needs_donor=True)
    matched_donor = _Scores(needs_donor=True)

    def interventions() -> _Interventions:
        yield baseline, hs
        yield ablated, h_abl
        for _ in range(n):
            r = _random_unit(rng, dim)
            r_proj = float(hs @ r)
            yield random_abl, hs - r_proj * r
            # Match source-removal norm and orient the edit against hs.
            yield matched_abl, hs - np.copysign(abs(proj_s), r_proj) * r
        yield swap, h_abl + write
        yield donor_only, hs + write
        for _ in range(n):
            yield random_swap, hs + delta_norm * _random_unit(rng, dim)
        # All matched writes start from ablation and preserve the write's
        # source-axis projection and norm, including the reversal control.
        yield reverse, h_abl + parallel - perpendicular
        for u in wrong_units:
            yield wrong, h_abl + parallel + orth_norm * u
        if independent:
            for _ in range(n):
                u = _orthogonal_unit(_random_unit(control_rng, dim), rs)
                while not np.any(u):
                    u = _orthogonal_unit(_random_unit(control_rng, dim), rs)
                yield matched_donor, h_abl + parallel + orth_norm * u

    score_states(interventions())
    base, abl, swapped = baseline.margins[0], ablated.margins[0], swap.margins[0]
    ablation_drop = base - abl
    ablation_random_drop = float(np.mean([base - x for x in random_abl.margins]))
    abl_ref = _control_summary(ablation_drop, [base - x for x in matched_abl.margins],
                               ablation_margin, alpha, bootstrap_rng, n_bootstrap)
    causally_relevant = bool(
        ablation_drop > ablation_margin
        and ablation_drop > ablation_random_drop + ablation_margin
        and _beats_controls(abl_ref, alpha)
    )

    # Preserve the historical joint contrast, but test the incremental write
    # separately on the same ablated state as its matched controls.
    write_swap_gain = base - swapped
    write_swap_random_gain = float(np.mean([base - x for x in random_swap.margins]))
    incremental = abl - swapped
    donor_only_gain = base - donor_only.margins[0]
    reversed_gain = abl - reverse.margins[0]
    wrong_gains = [abl - x for x in wrong.margins]

    donor_ref = None
    if independent:
        donor_ref = _control_summary(incremental, [abl - x for x in matched_donor.margins],
                                       swap_margin, alpha, bootstrap_rng, n_bootstrap)

    score_increment = score_reversed = score_ref = score_verified = None
    score_wrong: list[float] = []
    if measure_donor:
        score_abl = ablated.donors[0]
        score_increment = swap.donors[0] - score_abl
        score_reversed = reverse.donors[0] - score_abl
        score_wrong = [x - score_abl for x in wrong.donors]
        if independent:
            score_ref = _control_summary(score_increment, [x - score_abl for x in matched_donor.donors],
                                         donor_score_margin, alpha, bootstrap_rng, n_bootstrap)
        score_verified = bool(
            score_increment > donor_score_margin
            and score_increment - score_reversed > donor_score_margin
            and all(score_increment - x > donor_score_margin for x in score_wrong)
            and _beats_controls(score_ref, alpha)
        )

    checks = {
        "source_available": available,
        "source_causally_relevant": causally_relevant,
        "source_baseline_prefers_source": base > 0,
        "donor_available": donor_avail >= avail_floor and donor_strength > 1e-12,
        "independent_donor_component": independent,
        "control_resolution": resolution_ok,
        "legacy_joint_swap": write_swap_gain > swap_margin
        and write_swap_gain > write_swap_random_gain + swap_margin,
        "increment_over_ablation": incremental > swap_margin,
        "matched_random_donor": _beats_controls(donor_ref, alpha),
        "reversed_donor": incremental - reversed_gain > swap_margin,
        "wrong_donors": all(incremental - x > swap_margin for x in wrong_gains),
    }
    relative_supported = all(checks.values())
    if measure_donor or require_donor_score:
        checks["absolute_donor_score"] = bool(score_verified)
    failed = [name for name, passed in checks.items() if not passed]
    workspace_functional = not failed

    if workspace_functional:
        verdict = "workspace_functional"
    elif available and causally_relevant:
        verdict = "causal_not_writable"
    elif available:
        verdict = "available_only"
    else:
        verdict = "unidentified"

    evidence_scope = ("relative_margin_only" if not measure_donor
                      else "donor_score_confirmed" if score_verified
                      else "donor_score_not_confirmed")
    notes = [
        "Three-tier gate: availability != ablation != donor-specific write.",
        f"base_margin={base:.4f} delta_norm={delta_norm:.4f} verdict={verdict}",
        "Control intervals and tail ranks are conditional on this pair, not population CIs.",
        "A failed gate means insufficient evidence under this intervention, not absence of a workspace.",
    ]
    if not resolution_ok:
        notes.append(f"Insufficient random controls: minimum attainable tail rank is {1/(n+1):.6g}.")
    if not measure_donor:
        notes.append("No separate donor-target score supplied: a pass cannot distinguish target gain from further source suppression.")
    if not wrong_units:
        notes.append("No semantic wrong-donor readouts supplied; only synthetic negative controls were used.")
    if not independent:
        notes.append("No identifiable source-orthogonal donor write; matched donor reference unavailable.")

    return WorkspaceTierReport(
        availability_score=avail, ablation_drop=ablation_drop,
        ablation_random_drop=ablation_random_drop, write_swap_gain=write_swap_gain,
        write_swap_random_gain=write_swap_random_gain, available=available,
        causally_relevant=causally_relevant, workspace_functional=workspace_functional,
        verdict=verdict, notes=notes,
        base_margin=base, ablated_margin=abl, swapped_margin=swapped,
        donor_availability_score=donor_avail, donor_strength=donor_strength,
        independent_donor_norm=orth_norm, donor_incremental_gain=incremental,
        donor_only_gain=donor_only_gain, source_restore_gain=abl - base,
        reversed_donor_gain=reversed_gain, wrong_donor_gains=wrong_gains,
        matched_ablation_controls=abl_ref, matched_donor_controls=donor_ref,
        margin_flipped=base > 0 and swapped < 0,
        donor_score_increment=score_increment, donor_score_reversed_gain=score_reversed,
        donor_score_wrong_gains=score_wrong, donor_score_controls=score_ref,
        donor_score_verified=score_verified, evidence_scope=evidence_scope,
        relative_write_supported=relative_supported,
        workspace_donor_confirmed=bool(relative_supported and score_verified),
        require_donor_score=bool(require_donor_score), seed=int(seed),
        n_random_controls=n, n_bootstrap=n_bootstrap,
        random_control_resolution_sufficient=resolution_ok, failed_checks=failed,
    )


def summarize_workspace_cohort(
    reports: Sequence[WorkspaceTierReport], *,
    group_ids: Sequence[str | int] | None = None,
    alpha: float = 0.05, n_bootstrap: int = 2000, seed: int = 0,
) -> dict:
    """Bootstrap independent prompt groups, not random directions or layers.

    Group IDs identify dependent pairs (e.g. multiple donors from one prompt).
    Each group gets equal weight, and resampling is over groups. If omitted,
    each pair is assumed independent. At least two groups are required; with
    few groups or extreme pass fractions percentile CIs are unreliable. The
    directions/layers and the evaluation corpus must be specified independently
    of the holdout data; the CI is descriptive if selection used these data.
    """
    n_bootstrap = _positive_int(n_bootstrap, "n_bootstrap")
    if n_bootstrap < 200:
        raise ValueError("n_bootstrap must be at least 200 for interval estimation")
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    reports = list(reports)
    ids = list(range(len(reports))) if group_ids is None else list(group_ids)
    if len(ids) != len(reports):
        raise ValueError("group_ids must match reports")
    groups: dict[str | int, list[tuple[float, float]]] = {}
    for report, group in zip(reports, ids):
        gain = report.donor_incremental_gain
        if gain is None or not np.isfinite(gain):
            raise ValueError("cohort needs finite revised donor incremental gains")
        groups.setdefault(group, []).append((gain, float(report.workspace_functional)))
    if len(groups) < 2:
        raise ValueError("cohort uncertainty requires at least two independent groups")
    values = np.array([np.mean(g, axis=0) for g in groups.values()])
    rng = np.random.default_rng(seed)
    boot = _bootstrap_means(values[:, 0], rng, n_bootstrap)
    pass_boot = _bootstrap_means(values[:, 1], rng, n_bootstrap)
    return {
        "n_pairs": len(reports),
        "n_independent_groups": len(groups),
        "confidence_level": 1 - alpha,
        "mean_donor_incremental_gain": float(values[:, 0].mean()),
        "mean_donor_incremental_gain_ci": _reference_interval(boot, alpha),
        "workspace_pass_fraction": float(values[:, 1].mean()),
        "workspace_pass_fraction_ci": _reference_interval(pass_boot, alpha),
        "absolute_donor_score_measured_pairs": sum(r.donor_score_verified is not None for r in reports),
        "weighting": "equal group weight",
        "note": "Percentile bootstrap across independent held-out groups; not a multiple-testing correction.",
    }


__all__ = [
    "ControlSummary",
    "WorkspaceTierReport",
    "evaluate_workspace_batch",
    "evaluate_workspace_tiers",
    "summarize_workspace_cohort",
]

"""Automated mechanistic hypothesis generation and causal validation.

Every retained conclusion is tied to an experimental check. Unsupported
hypotheses are rejected rather than rewritten as explanations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


@dataclass
class Hypothesis:
    name: str
    claim: str
    experiment: str
    evidence: dict[str, Any] = field(default_factory=dict)
    status: str = "proposed"  # proposed | supported | rejected | inconclusive

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "claim": self.claim,
            "experiment": self.experiment,
            "evidence": self.evidence,
            "status": self.status,
        }


@dataclass
class ScientistReport:
    hypotheses: list[Hypothesis]
    retained: list[str]
    rejected: list[str]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "retained": list(self.retained),
            "rejected": list(self.rejected),
            "notes": list(self.notes),
        }


def generate_hypotheses(observations: dict[str, Any]) -> list[Hypothesis]:
    """Turn probe / ablation observations into competing mechanistic claims."""
    hyps: list[Hypothesis] = []
    if observations.get("semantic_cosine") is not None:
        hyps.append(
            Hypothesis(
                name="planted_semantic",
                claim="A semantic direction is present in the residual.",
                experiment="cosine_to_planted_direction",
            )
        )
    if observations.get("circuit_drop") is not None:
        hyps.append(
            Hypothesis(
                name="causal_circuit",
                claim="The candidate units are necessary for the behavior.",
                experiment="coordinate_ablation",
            )
        )
        hyps.append(
            Hypothesis(
                name="decoy_correlation",
                claim="A correlated decoy is the true cause.",
                experiment="decoy_ablation",
            )
        )
    if observations.get("workspace_transfer") is not None:
        hyps.append(
            Hypothesis(
                name="workspace_rw",
                claim="A workspace coordinate carries interchangeable state.",
                experiment="interchange_intervention",
            )
        )
    if observations.get("absent_search") is not None:
        hyps.append(
            Hypothesis(
                name="absent_mechanism",
                claim="A searched mechanism is present.",
                experiment="null_search",
            )
        )
    if not hyps:
        hyps.append(
            Hypothesis(
                name="unidentified",
                claim="No mechanistic claim is licensed by the observations.",
                experiment="none",
            )
        )
    return hyps


def validate_hypotheses(
    hypotheses: Sequence[Hypothesis],
    observations: dict[str, Any],
    *,
    drop_threshold: float = 0.2,
    cosine_threshold: float = 0.8,
) -> ScientistReport:
    retained: list[str] = []
    rejected: list[str] = []
    out: list[Hypothesis] = []
    for hyp in hypotheses:
        h = Hypothesis(**{**hyp.to_dict(), "evidence": dict(hyp.evidence)})
        if h.name == "planted_semantic":
            cos = float(observations.get("semantic_cosine", 0.0))
            h.evidence = {"cosine": cos}
            h.status = "supported" if cos >= cosine_threshold else "rejected"
        elif h.name == "causal_circuit":
            drop = float(observations.get("circuit_drop", 0.0))
            h.evidence = {"drop": drop}
            h.status = "supported" if drop >= drop_threshold else "rejected"
        elif h.name == "decoy_correlation":
            drop = float(observations.get("decoy_drop", 0.0))
            h.evidence = {"drop": drop}
            # Decoy claim is supported only if decoy ablation hurts; otherwise reject.
            h.status = "supported" if drop >= drop_threshold else "rejected"
        elif h.name == "workspace_rw":
            ok = bool(observations.get("workspace_transfer", False))
            h.evidence = {"transfer": ok}
            h.status = "supported" if ok else "rejected"
        elif h.name == "absent_mechanism":
            found = bool(observations.get("absent_search", False))
            h.evidence = {"found": found}
            h.status = "supported" if found else "rejected"
        else:
            h.status = "inconclusive"
        if h.status == "supported":
            retained.append(h.name)
        elif h.status == "rejected":
            rejected.append(h.name)
        out.append(h)
    return ScientistReport(
        hypotheses=out,
        retained=retained,
        rejected=rejected,
        notes=[
            "Supported means the named experiment cleared its threshold.",
            "Rejected hypotheses stay in the report as falsified claims.",
        ],
    )


def run_scientist(
    observations: dict[str, Any],
    *,
    extra_check: Callable[[Hypothesis], dict[str, Any]] | None = None,
) -> ScientistReport:
    hyps = generate_hypotheses(observations)
    if extra_check is not None:
        for hyp in hyps:
            hyp.evidence.update(extra_check(hyp))
    return validate_hypotheses(hyps, observations)

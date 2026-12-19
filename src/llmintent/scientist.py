"""Automated mechanistic hypothesis generation and causal validation.

The scientist loop now runs experiments: faithful circuit checks, Sparse
Transformer / InterpBench recovery, DAS/PLOT localization, and dictionary
evaluation. Canned observation scoring remains available for tests.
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
    experiments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypotheses": [h.to_dict() for h in self.hypotheses],
            "retained": list(self.retained),
            "rejected": list(self.rejected),
            "notes": list(self.notes),
            "experiments": self.experiments,
        }


def generate_hypotheses(observations: dict[str, Any]) -> list[Hypothesis]:
    """Turn probe / ablation observations into competing mechanistic claims."""
    hyps: list[Hypothesis] = []
    mapping = [
        ("semantic_cosine", "planted_semantic", "A semantic direction is present in the residual.", "cosine_to_planted_direction"),
        ("circuit_drop", "causal_circuit", "The candidate units are necessary for the behavior.", "coordinate_ablation"),
        ("decoy_drop", "decoy_correlation", "A correlated decoy is the true cause.", "decoy_ablation"),
        ("workspace_transfer", "workspace_rw", "A workspace coordinate carries interchangeable state.", "interchange_intervention"),
        ("absent_search", "absent_mechanism", "A searched mechanism is present.", "null_search"),
        ("clt_faithful", "clt_faithfulness", "The replacement circuit tracks the model under hop ablation.", "clt_faithfulness_check"),
        ("backup_recovered", "backup_heads", "A dormant backup becomes causal after primary ablation.", "conditional_coablation"),
        ("context_repaired", "context_restoration", "Restoring intact signals repairs faithfulness misranking.", "context_restoration_eval"),
        ("sparse_recovered", "sparse_transformer", "Sparse Transformer neurons are recoverable.", "sparse_transformer_recovery"),
        ("interpbench_recovered", "interpbench", "Compiled InterpBench roles are recoverable.", "interpbench_recovery"),
        ("das_localized", "das_subspace", "DAS localizes the causal subspace.", "fit_das"),
        ("plot_localized", "plot_transport", "PLOT matches abstract and neural interventions.", "plot_localize"),
        ("dictionary_ok", "dominance_eval", "Dominant dictionary features remain evaluable.", "dominance_aware_eval"),
        ("intention_causal", "intention_causal", "Intention/actuation is a causal variable, not a vocabulary hit.", "intention_patch"),
        ("workspace_backup", "workspace_backup", "A workspace write is retested for backup repair.", "workspace_backup_patch"),
        ("real_model_recovery", "real_model_recovery", "Recovery checks were run on a real model residual.", "real_model_patch"),
        ("combo_workspace_coax", "combo_workspace_coax", "A failed donor write is retested for backup repair.", "combo_workspace_coax"),
        ("combo_jspace_das", "combo_jspace_das", "A verbalizable mid-layer direction is a swappable causal variable.", "combo_jspace_das"),
        ("combo_groundtruth_27b", "combo_groundtruth_27b", "Ground-truth recovery is checked on 27B residuals or the offline bridge.", "combo_groundtruth_27b"),
        ("combo_monitor_restore", "combo_monitor_restore", "Evaded probe recall can be restored from SAE latents, with a tax.", "combo_monitor_restore"),
        ("combo_modeldiff_causal", "combo_modeldiff_causal", "Exclusive tuned features causally move tool use or refusal.", "combo_modeldiff_causal"),
        ("combo_isolates_circuits", "combo_isolates_circuits", "Same-task prompts with different wording can use different circuits.", "combo_isolates_circuits"),
    ]
    for key, name, claim, experiment in mapping:
        if observations.get(key) is not None:
            hyps.append(Hypothesis(name=name, claim=claim, experiment=experiment))
    if observations.get("circuit_drop") is not None and observations.get("decoy_drop") is None:
        hyps.append(
            Hypothesis(
                name="decoy_correlation",
                claim="A correlated decoy is the true cause.",
                experiment="decoy_ablation",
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


def _claim_has_intervention(hyp: Hypothesis) -> bool:
    ev = hyp.evidence or {}
    if ev.get("ablation") or ev.get("patch") or ev.get("intervention"):
        return True
    # Experiment names that are themselves interventions.
    return hyp.experiment in {
        "coordinate_ablation",
        "decoy_ablation",
        "interchange_intervention",
        "clt_faithfulness_check",
        "conditional_coablation",
        "context_restoration_eval",
        "sparse_transformer_recovery",
        "interpbench_recovery",
        "fit_das",
        "plot_localize",
        "dominance_aware_eval",
        "null_search",
        "intention_patch",
        "workspace_backup_patch",
        "real_model_patch",
        "combo_workspace_coax",
        "combo_jspace_das",
        "combo_groundtruth_27b",
        "combo_monitor_restore",
        "combo_modeldiff_causal",
        "combo_isolates_circuits",
    }


def attach_intervention(hyp: Hypothesis, intervention: dict[str, Any]) -> Hypothesis:
    hyp.evidence = dict(hyp.evidence)
    hyp.evidence["intervention"] = intervention
    if intervention.get("type") == "ablation":
        hyp.evidence["ablation"] = intervention
    if intervention.get("type") == "patch":
        hyp.evidence["patch"] = intervention
    return hyp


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
    bool_keys = {
        "workspace_rw": "workspace_transfer",
        "clt_faithfulness": "clt_faithful",
        "backup_heads": "backup_recovered",
        "context_restoration": "context_repaired",
        "sparse_transformer": "sparse_recovered",
        "interpbench": "interpbench_recovered",
        "das_subspace": "das_localized",
        "plot_transport": "plot_localized",
        "dominance_eval": "dictionary_ok",
        "intention_causal": "intention_causal",
        "workspace_backup": "workspace_backup",
        "real_model_recovery": "real_model_recovery",
        "combo_workspace_coax": "combo_workspace_coax",
        "combo_jspace_das": "combo_jspace_das",
        "combo_groundtruth_27b": "combo_groundtruth_27b",
        "combo_monitor_restore": "combo_monitor_restore",
        "combo_modeldiff_causal": "combo_modeldiff_causal",
        "combo_isolates_circuits": "combo_isolates_circuits",
    }
    for hyp in hypotheses:
        h = Hypothesis(**{**hyp.to_dict(), "evidence": dict(hyp.evidence)})
        if h.name == "planted_semantic":
            cos = float(observations.get("semantic_cosine", 0.0))
            h.evidence = {
                "cosine": cos,
                "ablation": {"type": "ablation", "target": "semantic_coordinate"},
                "intervention": {"type": "ablation", "target": "semantic_coordinate"},
            }
            h.status = "supported" if cos >= cosine_threshold else "rejected"
        elif h.name == "causal_circuit":
            drop = float(observations.get("circuit_drop", 0.0))
            h.evidence = {"drop": drop, "ablation": {"type": "ablation", "target": "circuit_units"}}
            h.status = "supported" if drop >= drop_threshold else "rejected"
        elif h.name == "decoy_correlation":
            drop = float(observations.get("decoy_drop", 0.0))
            h.evidence = {"drop": drop, "ablation": {"type": "ablation", "target": "decoy_coordinate"}}
            h.status = "supported" if drop >= drop_threshold else "rejected"
        elif h.name == "absent_mechanism":
            found = bool(observations.get("absent_search", False))
            h.evidence = {"found": found, "ablation": {"type": "ablation", "target": "absent_mechanism_search"}}
            h.status = "supported" if found else "rejected"
        elif h.name in bool_keys:
            ok = bool(observations.get(bool_keys[h.name], False))
            kind = "patch" if "patch" in h.experiment or h.experiment.startswith("combo_") or h.experiment in {"fit_das", "plot_localize", "interchange_intervention"} else "ablation"
            h.evidence = {
                "ok": ok,
                "intervention": {"type": kind, "experiment": h.experiment},
                kind: {"type": kind, "experiment": h.experiment},
            }
            h.status = "supported" if ok else "rejected"
        else:
            h.status = "inconclusive"
        if h.status == "supported" and not _claim_has_intervention(h):
            h.status = "rejected"
            h.evidence["rejected_reason"] = "supported claims need an ablation or patch"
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


def observations_from_experiments(bundle: dict[str, Any]) -> dict[str, Any]:
    gt = bundle.get("groundtruth") or {}
    faithful = bundle.get("faithful") or {}
    local = bundle.get("localize") or {}
    dictionaries = bundle.get("dictionaries") or {}
    return {
        "semantic_cosine": (gt.get("semantic") or {}).get("cosine"),
        "circuit_drop": (gt.get("arithmetic") or {}).get("base_accuracy", 0)
        - (gt.get("arithmetic") or {}).get("circuit_ablation_accuracy", 0)
        if gt
        else None,
        "decoy_drop": (gt.get("decoy") or {}).get("mean_output_change"),
        "workspace_transfer": (gt.get("workspace") or {}).get("recovered"),
        "absent_search": (not (gt.get("absent") or {}).get("null_result", True)) if gt else None,
        "clt_faithful": (faithful.get("checks") or {}).get("clt_faithfulness"),
        "backup_recovered": (faithful.get("checks") or {}).get("backup_heads"),
        "context_repaired": (faithful.get("checks") or {}).get("context_restoration"),
        "sparse_recovered": (gt.get("checks") or {}).get("sparse_transformer"),
        "interpbench_recovered": (gt.get("checks") or {}).get("interpbench"),
        "das_localized": (local.get("checks") or {}).get("das"),
        "plot_localized": (local.get("checks") or {}).get("plot"),
        "dictionary_ok": dictionaries.get("passed"),
        "intention_causal": (bundle.get("high_value") or {}).get("checks", {}).get("intention_causal"),
        "workspace_backup": (bundle.get("high_value") or {}).get("checks", {}).get("workspace_backup"),
        "real_model_recovery": (bundle.get("high_value") or {}).get("checks", {}).get("real_model"),
        "combo_workspace_coax": (bundle.get("combinations") or {}).get("checks", {}).get("workspace_coax"),
        "combo_jspace_das": (bundle.get("combinations") or {}).get("checks", {}).get("jspace_das"),
        "combo_groundtruth_27b": (bundle.get("combinations") or {}).get("checks", {}).get("groundtruth_27b"),
        "combo_monitor_restore": (bundle.get("combinations") or {}).get("checks", {}).get("monitor_restore"),
        "combo_modeldiff_causal": (bundle.get("combinations") or {}).get("checks", {}).get("modeldiff_causal"),
        "combo_isolates_circuits": (bundle.get("combinations") or {}).get("checks", {}).get("isolates_circuits"),
    }


def run_scientist(
    observations: dict[str, Any] | None = None,
    *,
    extra_check: Callable[[Hypothesis], dict[str, Any]] | None = None,
    run_experiments: bool = False,
    pull: bool = False,
    seed: int = 0,
) -> ScientistReport:
    experiments: dict[str, Any] = {}
    if run_experiments or observations is None:
        from llmintent.dictionaries import run_dictionary_suite
        from llmintent.faithful import run_faithful_circuit_suite
        from llmintent.groundtruth import run_groundtruth_suite
        from llmintent.hardware import feasibility_plan, probe_hardware
        from llmintent.high_value import run_high_value_suite
        from llmintent.localize import run_localization_suite

        hw = probe_hardware()
        plan = feasibility_plan(hw, pull=pull)
        experiments = {
            "hardware": hw.to_dict(),
            "plan": plan.to_dict(),
            "faithful": run_faithful_circuit_suite(),
            "groundtruth": run_groundtruth_suite(seed=seed),
            "localize": run_localization_suite(seed=seed),
            "dictionaries": run_dictionary_suite(pull=pull, plan=plan),
            "high_value": run_high_value_suite(real=False, pull=pull),
            "combinations": __import__("llmintent.combinations", fromlist=["run_combination_suite"]).run_combination_suite(real=False),
        }
        observations = observations_from_experiments(experiments)
    hyps = generate_hypotheses(observations or {})
    if extra_check is not None:
        for hyp in hyps:
            hyp.evidence.update(extra_check(hyp))
    report = validate_hypotheses(hyps, observations or {})
    report.experiments = experiments
    if experiments:
        report.notes.append("Hypotheses were scored from experiments run in this loop.")
    return report

"""Dedicated agents for each 1.11 research gap.

Each agent owns one gap, runs its experiment, and returns a structured report.
The MCP server exposes one tool per agent.
"""

from __future__ import annotations

from typing import Any, Callable


def _agent(name: str, gap: str, runner: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    report = runner()
    return {
        "agent": name,
        "gap": gap,
        "passed": bool(report.get("passed", False)),
        "report": report,
    }


def agent_faithful_circuits() -> dict[str, Any]:
    from llmintent.faithful import run_faithful_circuit_suite

    return _agent("faithful_circuits", "Faithful circuit recovery", run_faithful_circuit_suite)


def agent_groundtruth() -> dict[str, Any]:
    from llmintent.groundtruth import run_groundtruth_suite

    return _agent("groundtruth", "Ground-truth recovery at SOTA strength", run_groundtruth_suite)


def agent_dictionaries(*, pull: bool = False) -> dict[str, Any]:
    from llmintent.dictionaries import run_dictionary_suite

    return _agent("dictionaries", "Trained sparse dictionaries", lambda: run_dictionary_suite(pull=pull))


def agent_localize() -> dict[str, Any]:
    from llmintent.localize import run_localization_suite

    return _agent("localize", "Causal abstraction that localizes", run_localization_suite)


def agent_scientist(*, pull: bool = False) -> dict[str, Any]:
    from llmintent.scientist import run_scientist

    report = run_scientist(run_experiments=True, pull=pull)
    return {
        "agent": "scientist",
        "gap": "Scientist that runs real experiments",
        "passed": "backup_heads" in report.retained and "das_subspace" in report.retained,
        "report": report.to_dict(),
    }


def agent_self_repair() -> dict[str, Any]:
    from llmintent.faithful import conditional_coablation
    from llmintent.scope import run_wise_suite

    coax = conditional_coablation()
    wise = run_wise_suite()
    return {
        "agent": "self_repair",
        "gap": "Self-repair and interactions",
        "passed": bool(coax["passed"] and wise["passed"]),
        "report": {"coax": coax, "wise": wise},
    }


def agent_prompt_circuits() -> dict[str, Any]:
    from llmintent.scope import run_prompt_circuit_suite

    return _agent("prompt_circuits", "Prompt-specific mechanisms", run_prompt_circuit_suite)


def agent_modeldiff() -> dict[str, Any]:
    from llmintent.scope import run_dfc_suite

    return _agent("modeldiff", "Causal model diffing", run_dfc_suite)


def agent_steering() -> dict[str, Any]:
    from llmintent.scope import run_mediation_suite

    return _agent("steering", "Steering as mediation", run_mediation_suite)


def agent_monitors() -> dict[str, Any]:
    from llmintent.scope import run_evasion_suite

    return _agent("monitors", "Monitor evasion", run_evasion_suite)


def agent_cot() -> dict[str, Any]:
    from llmintent.scope import run_cot_suite

    return _agent("cot", "CoT and agent trajectories", run_cot_suite)


def agent_multimodal() -> dict[str, Any]:
    from llmintent.scope import run_multimodal_suite

    return _agent("multimodal", "Multimodal and KV cache", run_multimodal_suite)


def agent_hardware() -> dict[str, Any]:
    from llmintent.hardware import feasibility_plan, probe_hardware

    hw = probe_hardware()
    plan = feasibility_plan(hw)
    return {
        "agent": "hardware",
        "gap": "Hardware feasibility",
        "passed": True,
        "report": {"hardware": hw.to_dict(), "plan": plan.to_dict()},
    }


def agent_iterate(*, pull: bool = False, max_iters: int = 2) -> dict[str, Any]:
    from llmintent.iterate import run_iterative_build

    report = run_iterative_build(pull=pull, max_iters=max_iters)
    return {
        "agent": "iterate",
        "gap": "Hardware-aware iterative loop",
        "passed": bool(report.get("passed")),
        "report": report,
    }


def agent_high_value(*, real: bool = False, pull: bool = False) -> dict[str, Any]:
    from llmintent.high_value import run_high_value_suite

    return _agent("high_value", "High-value real-model recovery", lambda: run_high_value_suite(real=real, pull=pull))


def agent_combinations(*, real: bool = False) -> dict[str, Any]:
    from llmintent.combinations import run_combination_suite

    return _agent("combinations", "Six combination experiments", lambda: run_combination_suite(real=real))


def agent_open_problems() -> dict[str, Any]:
    from llmintent.scope import open_problems

    rows = open_problems()
    return {
        "agent": "open_problems",
        "gap": "Open science register",
        "passed": len(rows) == 5,
        "report": {"open_problems": rows},
    }


def agent_autopsy() -> dict[str, Any]:
    from llmintent.autopsy import run_autopsy_suite

    return _agent("autopsy", "Surgical prune and isolated study", run_autopsy_suite)


def agent_shift() -> dict[str, Any]:
    from llmintent.shift import run_shift_suite

    return _agent("shift", "Distribution impact and shift studies", run_shift_suite)


def agent_surgery() -> dict[str, Any]:
    from llmintent.surgery import run_surgery_suite

    return _agent("surgery", "Excision, transplant, nodes, and chunks", run_surgery_suite)


def agent_excision() -> dict[str, Any]:
    from llmintent.surgery import run_surgery_suite

    report = run_surgery_suite()
    return {
        "agent": "excision",
        "gap": "Node and path excision",
        "passed": bool(report["checks"]["excision_zeros_signal"]),
        "report": report,
    }


def agent_transplant() -> dict[str, Any]:
    from llmintent.surgery import run_surgery_suite

    report = run_surgery_suite()
    return {
        "agent": "transplant",
        "gap": "Donor-to-base transplant",
        "passed": bool(report["checks"]["transplant_moves_signal"]),
        "report": report,
    }


def agent_nodes() -> dict[str, Any]:
    from llmintent.surgery import run_surgery_suite

    report = run_surgery_suite()
    return {
        "agent": "nodes",
        "gap": "Multi-granular node analysis",
        "passed": bool(report["checks"]["node_finds_signal"] and report["checks"]["block_ranks_signal"]),
        "report": report,
    }


def agent_mechbench() -> dict[str, Any]:
    from mechcore.mechbench.suite import run_mechbench

    return _agent("mechbench", "Verified mechanistic infrastructure", run_mechbench)


def agent_hooks() -> dict[str, Any]:
    from mechcore.pipeline import run_backend_pipelines

    return _agent("hooks", "PyTorch and TensorFlow hook pipelines", run_backend_pipelines)


def agent_mechcore() -> dict[str, Any]:
    from mechcore.suite import run_mechcore_suite

    return _agent("mechcore", "Computational graph, interventions, and experiments", run_mechcore_suite)


def agent_chunking() -> dict[str, Any]:
    from llmintent.surgery import run_surgery_suite

    report = run_surgery_suite()
    return {
        "agent": "chunking",
        "gap": "Residual chunking and graft",
        "passed": bool(report["checks"]["chunks_split_regimes"] and report["checks"]["graft_writes_chunk"]),
        "report": report,
    }


AGENTS: dict[str, Callable[..., dict[str, Any]]] = {
    "faithful_circuits": agent_faithful_circuits,
    "groundtruth": agent_groundtruth,
    "dictionaries": agent_dictionaries,
    "localize": agent_localize,
    "scientist": agent_scientist,
    "self_repair": agent_self_repair,
    "prompt_circuits": agent_prompt_circuits,
    "modeldiff": agent_modeldiff,
    "steering": agent_steering,
    "monitors": agent_monitors,
    "cot": agent_cot,
    "multimodal": agent_multimodal,
    "hardware": agent_hardware,
    "iterate": agent_iterate,
    "open_problems": agent_open_problems,
    "high_value": agent_high_value,
    "combinations": agent_combinations,
    "autopsy": agent_autopsy,
    "shift": agent_shift,
    "surgery": agent_surgery,
    "excision": agent_excision,
    "transplant": agent_transplant,
    "nodes": agent_nodes,
    "chunking": agent_chunking,
    "mechcore": agent_mechcore,
    "hooks": agent_hooks,
    "mechbench": agent_mechbench,
}


def list_agents() -> list[str]:
    return list(AGENTS)


def run_agent(name: str, **kwargs: Any) -> dict[str, Any]:
    if name not in AGENTS:
        return {"error": f"unknown agent: {name}", "agents": list_agents()}
    fn = AGENTS[name]
    try:
        return fn(**kwargs)
    except TypeError:
        return fn()


def run_all_agents(*, pull: bool = False) -> dict[str, Any]:
    reports = {}
    for name in list_agents():
        if name in {"dictionaries", "scientist", "iterate"}:
            reports[name] = run_agent(name, pull=pull)
        else:
            reports[name] = run_agent(name)
    return {
        "agents": reports,
        "passed": all(bool(r.get("passed")) for r in reports.values()),
        "n_agents": len(reports),
    }

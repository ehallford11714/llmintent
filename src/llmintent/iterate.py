"""Hardware-aware iterative interpretability loop.

Iteration 0 always runs local faithful-circuit, ground-truth, localization,
and dictionary checks. Later iterations escalate only when the machine can
support the next step: a 5090 / high-VRAM plan may pull a public SAE, while
CPU or low free VRAM stays on the local testbeds.
"""

from __future__ import annotations

from typing import Any

from llmintent.dictionaries import run_dictionary_suite
from llmintent.faithful import run_faithful_circuit_suite
from llmintent.groundtruth import run_groundtruth_suite
from llmintent.hardware import feasibility_plan, probe_hardware
from llmintent.localize import run_localization_suite


def run_iterative_build(
    *,
    max_iters: int = 3,
    pull: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    hw = probe_hardware()
    plan = feasibility_plan(hw, pull=pull)
    history: list[dict[str, Any]] = []
    passed = False
    for step in range(max(1, int(max_iters))):
        want_pull = bool(step >= 1 and plan.allow_pull)
        faithful = run_faithful_circuit_suite()
        ground = run_groundtruth_suite(seed=seed)
        local = run_localization_suite(seed=seed)
        dictionaries = run_dictionary_suite(pull=want_pull, plan=plan)
        row = {
            "iteration": step,
            "pulled": bool(dictionaries.get("pull", {}).get("pulled")),
            "faithful": faithful["passed"],
            "groundtruth": ground["passed"],
            "localize": local["passed"],
            "dictionaries": dictionaries["passed"],
        }
        row["passed"] = all(
            [row["faithful"], row["groundtruth"], row["localize"], row["dictionaries"]]
        )
        history.append(row)
        passed = bool(row["passed"])
        if passed and (step >= 1 or not pull or not plan.allow_pull):
            break
        if not plan.allow_pull:
            break
    return {
        "schema": "llmintent.iterate/v1",
        "hardware": hw.to_dict(),
        "plan": plan.to_dict(),
        "iterations": history,
        "passed": passed,
        "n_iterations": len(history),
    }

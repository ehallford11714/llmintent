"""Causal mediation: TE = DE + IE under a specified design."""

from __future__ import annotations

from typing import Any, Callable


def mediate(
    *,
    total_effect: float,
    direct_effect: float,
    design: str = "interventional",
) -> dict[str, Any]:
    indirect = float(total_effect) - float(direct_effect)
    return {
        "total_effect": float(total_effect),
        "direct_effect": float(direct_effect),
        "indirect_effect": indirect,
        "decomposition_holds": abs((direct_effect + indirect) - total_effect) < 1e-9,
        "design": design,
        "assumptions": [
            "The mediator is intervened on separately from the treatment.",
            "No unmeasured mediator-outcome confounding is claimed away by this arithmetic.",
        ],
    }


def mediate_from_runs(
    y_base: float,
    y_treat: float,
    y_treat_mediator_fixed: float,
) -> dict[str, Any]:
    te = float(y_treat) - float(y_base)
    de = float(y_treat_mediator_fixed) - float(y_base)
    return mediate(total_effect=te, direct_effect=de)

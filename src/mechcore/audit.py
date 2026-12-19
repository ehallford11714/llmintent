"""Audit of duplicated LLMIntent instrumentation that MechanisticCore now owns."""

from __future__ import annotations

from typing import Any

DUPLICATED_SITES: list[dict[str, str]] = [
    {"path": "llmintent.forward.forward_hidden_states", "role": "trace", "reuse": "HuggingFaceBackend.trace"},
    {"path": "llmintent.anatomy.capture.capture_hidden_last_token", "role": "cache", "reuse": "ActivationCache"},
    {"path": "llmintent.heighten.intervention.steering_hooks", "role": "steer", "reuse": "intervene_hooks + Steer"},
    {"path": "llmintent.anatomy.ablation.ablate_model", "role": "ablate", "reuse": "Ablate"},
    {"path": "llmintent.anatomy.cascade.no_op_hooks", "role": "hooks", "reuse": "capture_hooks"},
    {"path": "llmintent.anatomy.component.ablate_ffn_units", "role": "ablate", "reuse": "Ablate"},
    {"path": "llmintent.retracement.transformer", "role": "hooks", "reuse": "intervene_hooks"},
    {"path": "llmintent.jspace.workspace_model", "role": "patch", "reuse": "Patch"},
    {"path": "llmintent.surgery.excise_nodes", "role": "ablate", "reuse": "Ablate"},
    {"path": "llmintent.surgery.transplant_nodes", "role": "patch", "reuse": "Patch"},
    {"path": "llmintent.science.interchange_intervention", "role": "patch", "reuse": "Patch"},
    {"path": "llmintent.circuits.patch_feature", "role": "patch", "reuse": "Patch"},
    {"path": "llmintent.instream", "role": "hooks", "reuse": "capture_hooks"},
    {"path": "llmintent.memslot", "role": "hooks", "reuse": "capture_hooks"},
]


def audit_duplication() -> dict[str, Any]:
    roles: dict[str, int] = {}
    for row in DUPLICATED_SITES:
        roles[row["role"]] = roles.get(row["role"], 0) + 1
    return {
        "n_sites": len(DUPLICATED_SITES),
        "roles": roles,
        "sites": list(DUPLICATED_SITES),
        "notes": [
            "These sites implemented capture, hooks, patching, or ablation separately.",
            "MechanisticCore is the shared graph, cache, and intervention engine.",
            "LLMIntent remains the semantic, cognitive, and behavioral consumer.",
        ],
    }

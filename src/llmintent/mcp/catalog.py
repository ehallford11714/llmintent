"""Discover MCP servers an agent can attach to."""

from __future__ import annotations

import importlib.util
from typing import Any


SERVERS = (
    {
        "id": "llmintent",
        "module": "llmintent.mcp",
        "command": ["python", "-m", "llmintent.mcp"],
        "role": "semantic, cognitive, and behavioral interpretation",
    },
    {
        "id": "mechcore",
        "module": "mechcore.mcp",
        "command": ["python", "-m", "mechcore.mcp"],
        "role": "computational graph, hooks, interventions, MechBench",
    },
    {
        "id": "extractum",
        "module": "extractum.mcp",
        "command": ["python", "-m", "extractum.mcp"],
        "role": "grounded project evidence",
    },
    {
        "id": "autocausal",
        "module": "autocausal.mcp",
        "command": ["python", "-m", "autocausal.mcp"],
        "role": "causal estimation and evidence grading",
    },
    {
        "id": "datamine",
        "module": "datamine.mcp",
        "command": ["python", "-m", "datamine.mcp"],
        "role": "feature and pattern discovery",
    },
    {
        "id": "causalbridge",
        "module": "causalbridge.mcp",
        "command": ["python", "-m", "causalbridge.mcp"],
        "role": "research orchestration and app discovery",
    },
)


def _available(module: str) -> bool:
    root = module.split(".", 1)[0]
    return importlib.util.find_spec(root) is not None


def mcp_catalog() -> dict[str, Any]:
    rows = []
    for server in SERVERS:
        rows.append({**server, "available": _available(server["module"])})
    return {
        "servers": rows,
        "available": [row["id"] for row in rows if row["available"]],
        "missing": [row["id"] for row in rows if not row["available"]],
        "agent_loop": [
            "li_mcp_catalog",
            "li_compile",
            "li_anatomy",
            "li_identify",
            "li_pipeline",
            "mc_bench",
            "li_scientist",
            "li_draft",
        ],
    }

"""Excision, transplant, node analysis, and chunking."""

from __future__ import annotations

from llmintent.agents import list_agents, run_agent
from llmintent.mcp import MCP_TOOLS, dispatch
from llmintent.surgery import run_surgery_suite, surgery_anchors


def test_surgery_suite_passes():
    report = run_surgery_suite()
    assert report["passed"]
    assert report["nodes"]["top_node"] == 0
    assert report["intervention"]["excision"]["type"] == "ablation"
    assert report["intervention"]["transplant"]["type"] == "patch"


def test_surgery_anchors():
    ids = {row["id"] for row in surgery_anchors()}
    assert {"activation_patching", "ipe", "neural_chunking", "node_pruning"} <= ids


def test_mcp_and_agents_expose_surgery():
    names = {t["name"] for t in MCP_TOOLS}
    needed = {
        "li_surgery",
        "li_excision",
        "li_transplant",
        "li_nodes",
        "li_chunking",
        "li_autopsy",
        "li_shift",
    }
    assert needed <= names
    assert dispatch("li_surgery")["passed"]
    assert dispatch("li_excision")["passed"]
    assert dispatch("li_transplant")["passed"]
    agents = set(list_agents())
    assert {"surgery", "excision", "transplant", "nodes", "chunking", "autopsy", "shift"} <= agents
    assert run_agent("surgery")["passed"]
    assert run_agent("autopsy")["passed"]
    assert run_agent("shift")["passed"]

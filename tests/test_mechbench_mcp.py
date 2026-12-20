"""MechBench, Graph IR, and agent MCP catalog."""

from __future__ import annotations

from llmintent.mcp import MCP_TOOLS, dispatch
from llmintent.mcp.catalog import mcp_catalog
from llmintent.mcp.install import host_configs
from mechcore.mcp.server import MCP_TOOLS as MC_TOOLS
from mechcore.mcp.server import dispatch as mc_dispatch
from mechcore.mechbench.suite import run_mechbench


def test_mechbench_passes():
    report = run_mechbench()
    assert report["passed"]
    assert report["checks"]["native_parity"]
    assert report["checks"]["attention_sites"]
    assert report["ir"]["n_operations"] >= 2


def test_agent_mcp_catalog_and_new_tools():
    names = {t["name"] for t in MCP_TOOLS}
    needed = {
        "li_mcp_catalog",
        "li_mechbench",
        "li_graph_ir",
        "li_adapter",
        "li_attention",
        "li_compile_experiment",
        "li_identify",
        "li_pipeline",
    }
    assert needed <= names
    catalog = dispatch("li_mcp_catalog")
    assert "llmintent" in catalog["available"]
    assert "mechcore" in catalog["available"]
    assert dispatch("li_mechbench")["passed"]
    assert dispatch("li_graph_ir")["n_operations"] >= 2
    hosts = host_configs()
    assert "llmintent" in hosts["hosts"]["cursor"]["config"]["mcpServers"]
    assert "mechcore" in hosts["hosts"]["cursor"]["config"]["mcpServers"]


def test_mechcore_mcp_dispatch():
    names = {t["name"] for t in MC_TOOLS}
    assert {"mc_status", "mc_graph", "mc_bench", "mc_attention"} <= names
    assert mc_dispatch("mc_status")["name"] == "mechcore"
    assert mc_dispatch("mc_bench")["passed"]
    assert mcp_catalog()["agent_loop"][0] == "li_mcp_catalog"

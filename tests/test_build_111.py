"""Validate the 1.11 research build, dedicated agents, and MCP tools."""

from __future__ import annotations

from llmintent.agents import list_agents, run_agent, run_all_agents
from llmintent.faithful import run_faithful_circuit_suite
from llmintent.groundtruth import run_groundtruth_suite
from llmintent.hardware import feasibility_plan, probe_hardware
from llmintent.iterate import run_iterative_build
from llmintent.localize import run_localization_suite
from llmintent.mcp import MCP_TOOLS, dispatch
from llmintent.scope import open_problems, run_scope_suite
from llmintent.scientist import run_scientist


def test_critical_suites_pass():
    assert run_faithful_circuit_suite()["passed"]
    gt = run_groundtruth_suite()
    assert gt["passed"]
    assert gt["checks"]["sparse_transformer"]
    assert gt["checks"]["interpbench"]
    assert run_localization_suite()["passed"]


def test_hardware_plan_and_iterate():
    hw = probe_hardware()
    plan = feasibility_plan(hw, pull=False)
    assert plan.device in {"cpu", "cuda"}
    assert plan.allow_pull is False
    report = run_iterative_build(pull=False, max_iters=2)
    assert report["passed"]
    assert report["hardware"]["tier"]


def test_scope_and_open_problems():
    scope = run_scope_suite()
    assert scope["passed"]
    assert len(open_problems()) == 5


def test_scientist_runs_experiments():
    report = run_scientist(run_experiments=True)
    assert "backup_heads" in report.retained
    assert "das_subspace" in report.retained
    assert report.experiments["faithful"]["passed"]


def test_dedicated_agents():
    names = list_agents()
    assert "faithful_circuits" in names
    assert "open_problems" in names
    out = run_all_agents(pull=False)
    assert out["passed"]
    assert run_agent("hardware")["passed"]


def test_mcp_exposes_research_agents():
    names = {t["name"] for t in MCP_TOOLS}
    needed = {
        "li_hardware",
        "li_iterate",
        "li_faithful",
        "li_groundtruth",
        "li_dictionaries",
        "li_localize",
        "li_scientist",
        "li_self_repair",
        "li_prompt_circuits",
        "li_modeldiff",
        "li_steering",
        "li_monitors",
        "li_cot",
        "li_multimodal",
        "li_scope",
        "li_agents",
        "li_open_problems",
    }
    assert needed <= names
    assert dispatch("li_faithful")["passed"]
    assert dispatch("li_hardware")["report"]["hardware"]["tier"]
    assert dispatch("li_open_problems")["passed"]
    listed = dispatch("li_agents")
    assert "scientist" in listed["agents"]

"""High-value recovery and the six combination experiments."""

from __future__ import annotations

from llmintent.combinations import run_combination_suite
from llmintent.high_value import demo_high_value_arrays, run_high_value_suite
from llmintent.mcp import MCP_TOOLS, dispatch
from llmintent.scientist import run_scientist


def test_high_value_offline_suite():
    demo = demo_high_value_arrays()
    assert demo["intention"]["passed"]
    assert demo["workspace"]["passed"]
    report = run_high_value_suite(real=False, pull=False)
    assert report["passed"]
    assert report["real_model"]["status"] == "skipped"


def test_combination_suite_passes():
    report = run_combination_suite(real=False)
    assert report["passed"]
    assert set(report["checks"]) == {
        "workspace_coax",
        "jspace_das",
        "groundtruth_27b",
        "monitor_restore",
        "modeldiff_causal",
        "isolates_circuits",
    }


def test_scientist_claims_have_interventions():
    report = run_scientist(run_experiments=True)
    assert report.retained
    for hyp in report.hypotheses:
        if hyp.status == "supported":
            assert hyp.evidence.get("ablation") or hyp.evidence.get("patch") or hyp.evidence.get("intervention")
    assert "combo_workspace_coax" in report.retained
    assert "intention_causal" in report.retained


def test_mcp_high_value_and_combinations():
    names = {t["name"] for t in MCP_TOOLS}
    assert {"li_high_value", "li_combinations"} <= names
    assert dispatch("li_high_value")["passed"]
    assert dispatch("li_combinations")["passed"]

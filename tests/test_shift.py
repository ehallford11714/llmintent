"""Distribution impact analysis and shift studies."""

from __future__ import annotations

from llmintent.mcp import MCP_TOOLS, dispatch
from llmintent.shift import distribution_impact, run_shift_suite, shift_anchors


def test_shift_suite_passes():
    report = run_shift_suite()
    assert report["passed"]
    assert report["impact"]["mean_kl"] > 0
    assert report["rotation"]["mean_principal_angle"] > 0


def test_identical_distributions_have_zero_impact():
    p = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]
    impact = distribution_impact(p, p)
    assert impact["mean_kl"] < 1e-9
    assert impact["top1_flip_rate"] == 0.0


def test_shift_anchors_and_mcp():
    ids = {row["id"] for row in shift_anchors()}
    assert {"gae", "sparsity_ood", "two_pathway", "eigentrack"} <= ids
    names = {t["name"] for t in MCP_TOOLS}
    assert "li_shift" in names
    assert dispatch("li_shift")["passed"]

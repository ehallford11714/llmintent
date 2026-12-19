"""Autopsy: surgical pruning and isolated study."""

from __future__ import annotations

from llmintent.autopsy import research_anchors, run_autopsy_suite, study_in_isolation, demo_weights
from llmintent.mcp import MCP_TOOLS, dispatch


def test_autopsy_suite_recovers_planted_sparse_readout():
    report = run_autopsy_suite()
    assert report["passed"]
    assert report["report"]["sufficiency"]
    assert report["report"]["necessity"]
    assert report["intervention"]["type"] == "ablation"


def test_random_mask_is_the_control():
    W, X, y = demo_weights()
    report = study_in_isolation(W, X, y, keep_frac=0.34)
    assert report.isolated_kept_score >= report.random_kept_score


def test_research_anchors_present():
    ids = {row["id"] for row in research_anchors()}
    assert "gao_weight_sparse" in ids
    assert "scalpel" in ids


def test_mcp_autopsy():
    names = {t["name"] for t in MCP_TOOLS}
    assert "li_autopsy" in names
    out = dispatch("li_autopsy")
    assert out["passed"]

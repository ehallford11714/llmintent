"""Internal-logit semantics and visualization."""

from __future__ import annotations

from pathlib import Path

from llmintent.internal_logits import (
    classify_token,
    demo_logit_stack,
    interpret_logit_stack,
    run_internal_logit_demo,
)
from llmintent.mcp import dispatch
from llmintent.viz.logits import render_demo_logit_viz


def test_classify_token_families():
    assert classify_token("because") == "causal"
    assert classify_token("7") == "number"
    assert classify_token("dark") == "sensory"
    assert classify_token("the") == "function"


def test_demo_logit_stack_emergence():
    logits, vocab = demo_logit_stack()
    report = interpret_logit_stack(logits, vocab, track=["wet", "because", "dark"])
    assert report.final_token == "wet"
    assert report.emergence["wet"] is not None
    assert report.layers[0].top_families[0] in {"sensory", "function"}
    assert report.layers[-1].agrees_with_final
    payload = run_internal_logit_demo()
    assert payload["passed"]


def test_logit_viz_writes_html(tmp_path: Path):
    files = render_demo_logit_viz(str(tmp_path))
    html = Path(files["html"]).read_text(encoding="utf-8")
    assert "Internal logit semantics" in html
    assert Path(files["heatmap"]).exists()
    assert Path(files["ranks"]).exists()
    assert Path(files["curves"]).exists()


def test_mcp_internal_logits(tmp_path: Path):
    out = dispatch("li_internal_logits", {"output_dir": str(tmp_path)})
    assert out["passed"]
    assert Path(out["files"]["html"]).exists()

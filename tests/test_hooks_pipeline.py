"""PyTorch and TensorFlow hook identification and pipelines."""

from __future__ import annotations

import pytest
import torch

from llmintent.agents import run_agent
from llmintent.mcp import MCP_TOOLS, dispatch
from mechcore.backends.tensorflow import tensorflow_available
from mechcore.instrumentation.identify import identify_model
from mechcore.pipeline import TinyTorch, run_backend_pipelines, run_hook_pipeline


def test_pytorch_identify_anchors_leaf_modules():
    report = identify_model(TinyTorch(), backend="pytorch")
    assert report["n_sites"] >= 2
    assert all(anchor for anchor in report["anchors"])
    assert report["sites"][0]["hooks"] == ["forward_pre", "forward"]


def test_pytorch_pipeline_parity_and_intervention():
    report = run_hook_pipeline(backend="pytorch")
    assert report["passed"]
    assert report["parity"]["parity"]
    assert report["intervened"]


def test_tensorflow_pipeline_or_unavailable():
    report = run_hook_pipeline(backend="tensorflow")
    if tensorflow_available():
        assert report["passed"]
        assert report["anchors"]
    else:
        assert report["available"] is False
        assert "not installed" in report["reason"]


def test_backend_suite_and_mcp():
    suite = run_backend_pipelines()
    assert suite["pytorch"]["passed"]
    names = {t["name"] for t in MCP_TOOLS}
    assert {"li_identify", "li_hooks", "li_pipeline"} <= names
    ident = dispatch("li_identify", {"backend": "pytorch"})
    assert ident["n_sites"] >= 2
    assert dispatch("li_pipeline", {"backend": "pytorch"})["passed"]
    assert run_agent("hooks")["passed"]


def test_tiny_torch_forward_still_runs():
    model = TinyTorch()
    out = model(torch.randn(2, 4))
    assert tuple(out.shape) == (2, 3)

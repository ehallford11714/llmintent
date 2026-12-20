"""Stdio MCP server for MechanisticCore."""

from __future__ import annotations

import argparse
from typing import Any

from llmintent.mcp.protocol import run_mcp_loop

MCP_TOOLS: list[dict[str, Any]] = [
    {"name": "mc_status", "description": "MechanisticCore version and tool list.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "mc_graph", "description": "Extract Graph IR from the offline residual stack or a tiny torch model.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "mc_adapter", "description": "Detect an architecture adapter and report capabilities.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "mc_attention", "description": "Capture eager Q/K/V, scores, and patterns.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "mc_compile", "description": "Compile and run a cached intervention plan.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "mc_bench", "description": "Run MechBench infrastructure checks.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "mc_pipeline", "description": "Run the PyTorch or TensorFlow hook pipeline.", "inputSchema": {"type": "object", "properties": {"backend": {"type": "string", "default": "pytorch"}}}},
]


def dispatch(name: str, args: dict[str, Any] | None = None) -> Any:
    args = args or {}
    if name == "mc_status":
        from mechcore import __version__

        return {"name": "mechcore", "version": __version__, "tools": [t["name"] for t in MCP_TOOLS]}
    if name == "mc_graph":
        from mechcore.ir.extract import extract_ir
        from mechcore.pipeline import TinyTorch

        return extract_ir(TinyTorch()).to_dict()
    if name == "mc_adapter":
        from mechcore.adapters.detect import detect_adapter
        from mechcore.pipeline import TinyTorch

        adapter = detect_adapter(TinyTorch())
        return {"adapter": adapter.name, "capabilities": adapter.capabilities(), "nodes": adapter.discover_nodes()}
    if name == "mc_attention":
        import torch
        from mechcore.attention.sites import EagerAttention, capture_attention, decompose_qk_ov

        module = EagerAttention()
        x = torch.randn(1, 4, 8)
        return {"capture": capture_attention(module, x), "decompose": decompose_qk_ov(module)}
    if name == "mc_compile":
        from mechcore.core.node import NodeRef
        from mechcore.interventions.ops import Ablate
        from mechcore.model import ArrayModel
        from mechcore.runtime.compiler import compile_experiment

        model = ArrayModel()
        plan = compile_experiment(
            model,
            prompt="compile",
            interventions=[Ablate(target=NodeRef(layer=1, component="residual", tensor="post"), mode="zero")],
            optimize=["cache_reuse"],
        )
        return plan.execute()
    if name == "mc_bench":
        from mechcore.mechbench.suite import run_mechbench

        return run_mechbench()
    if name == "mc_pipeline":
        from mechcore.pipeline import run_hook_pipeline

        return run_hook_pipeline(backend=str(args.get("backend") or "pytorch"))
    return {"error": f"unknown tool: {name}", "tools": [t["name"] for t in MCP_TOOLS]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MechanisticCore MCP server")
    parser.parse_args(argv)
    from mechcore import __version__

    return run_mcp_loop(
        server_name="mechcore",
        server_version=__version__,
        list_tools=lambda: MCP_TOOLS,
        call_tool=dispatch,
        instructions="MechanisticCore MCP. Graph IR, adapters, attention sites, compiler, MechBench.",
    )

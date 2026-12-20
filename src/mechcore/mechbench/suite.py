"""MechBench: verified infrastructure checks. Test count is not a quality score."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from mechcore.adapters.detect import detect_adapter
from mechcore.attention.sites import EagerAttention, capture_attention, decompose_qk_ov
from mechcore.core.node import NodeRef
from mechcore.instrumentation.hooks import capture_hooks
from mechcore.interventions.ops import Patch
from mechcore.ir.extract import extract_ir
from mechcore.model import ArrayModel
from mechcore.pipeline import TinyTorch, run_hook_pipeline
from mechcore.runtime.compiler import compile_experiment, estimate_resources
from mechcore.runtime.parity import numerical_parity
from mechcore.storage.trace_store import TraceStore


def run_mechbench(seed: int = 0) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = TinyTorch()
    inputs = torch.randn(2, 4)
    adapter = detect_adapter(model)
    ir = extract_ir(model, inputs)
    with torch.no_grad():
        native = model(inputs).detach().cpu().numpy()
    store: dict[int, torch.Tensor] = {}
    with torch.no_grad(), capture_hooks(list(model.layers), store):
        hooked = model(inputs).detach().cpu().numpy()
    leftover = [mod for mod in model.layers if getattr(mod, "_forward_hooks", None)]
    parity = numerical_parity(native, hooked)
    pipe = run_hook_pipeline(backend="pytorch", seed=seed)

    attn = EagerAttention()
    x = torch.randn(2, 5, 8)
    captured = capture_attention(attn, x)
    decomp = decompose_qk_ov(attn)

    array = ArrayModel(seed=seed)
    clean = array.trace("donor")
    node = NodeRef(layer=1, component="residual", tensor="post")
    plan = compile_experiment(
        array,
        prompt="corrupt",
        interventions=[Patch(target=node, source=clean[node])],
        optimize=["cache_reuse"],
    )
    executed = plan.execute()
    traces = TraceStore()
    traces.put("clean", clean)
    frame = traces.to_feature_frame()
    resources = estimate_resources()

    checks = {
        "native_parity": parity["parity"],
        "hook_cleanup": leftover == [] or all(len(mod._forward_hooks) == 0 for mod in model.layers),
        "ir_has_ops": len(ir.operations) >= 2,
        "adapter_detected": adapter.name in {"generic_transformer", "gpt2", "llama_like"},
        "adapter_reports_unsupported": bool(adapter.capabilities().get("unsupported")),
        "pipeline_parity": pipe["passed"],
        "attention_sites": all(captured["sites"][site]["available"] for site in ("q", "k", "v", "pattern")),
        "qk_ov_decomposed": decomp["qk_frobenius"] > 0 and decomp["ov_frobenius"] > 0,
        "compiler_runs": executed["n_interventions"] == 1,
        "tracestore_frame": len(frame) == 1,
        "resource_estimate": resources["estimated_bytes"] > 0,
        "deterministic_replay": bool(np.allclose(array.trace("donor").logits, array.intervene("donor", []).logits)),
    }
    return {
        "schema": "mechcore.mechbench/v1",
        "passed": all(checks.values()),
        "checks": checks,
        "ir": {"source": ir.source, "fallback": ir.fallback, "n_operations": len(ir.operations)},
        "adapter": adapter.capabilities(),
        "attention": captured,
        "compiler": executed,
        "resources": resources,
        "notes": [
            "MechBench verifies the local runtime. It is not a TransformerLens bake-off.",
            "Unsupported architecture sites stay listed in adapter capabilities.",
        ],
    }

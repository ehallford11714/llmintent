"""Offline MechanisticCore suite used by CLI, MCP, and tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from mechcore.audit import audit_duplication
from mechcore.backends.base import backend_status
from mechcore.benchmarks import run_core_benchmarks
from mechcore.circuits.faithfulness import circuit_faithfulness
from mechcore.core.graph import transformer_graph
from mechcore.core.node import NodeRef
from mechcore.decomposition.residual import residual_delta
from mechcore.interventions.ops import Ablate, Patch, Project, Steer
from mechcore.model import ArrayModel
from mechcore.operator import InterpretabilityOperator


def run_mechcore_suite(seed: int = 0) -> dict[str, Any]:
    model = ArrayModel(seed=seed)
    clean_prompt = "The capital of France is"
    corrupt_prompt = "The capital of Germany is"
    clean = model.trace(clean_prompt)
    node = NodeRef(layer=1, component="residual", tensor="post")
    patch = Patch(target=node, source=clean[node])
    patched = model.intervene(corrupt_prompt, [patch])
    experiment = model.experiment(corrupt_prompt, [patch])
    ablated = model.intervene(corrupt_prompt, [Ablate(target=node, mode="zero")])
    direction = np.zeros(model.width)
    direction[0] = 1.0
    steered = model.intervene(corrupt_prompt, [Steer(target=node, direction=direction, coefficient=0.8)])
    projected = model.intervene(
        corrupt_prompt,
        [Project(target=node, basis=direction, erase=True)],
    )
    graph = transformer_graph(model.n_layers)
    resid = residual_delta(
        clean[NodeRef(layer=0, component="residual", tensor="post")],
        clean[NodeRef(layer=1, component="residual", tensor="post")],
    )
    faith = circuit_faithfulness(clean.logits, patched.logits)
    operator = InterpretabilityOperator(
        name="logit_lens",
        read=lambda trace: trace[node],
        transform=lambda state: state,
        write=None,
        evaluate=lambda trace: int(np.argmax(trace.logits)),
    )
    lens = operator.run(model, clean_prompt)
    parsed = NodeRef.parse(node.key())
    checks = {
        "address_roundtrip": parsed.layer == 1 and parsed.component == "residual",
        "trace_has_residual": node.key() in clean.states,
        "patch_moves_logits": float(np.linalg.norm(patched.logits - model.trace(corrupt_prompt).logits)) > 1e-6,
        "ablation_moves_logits": float(np.linalg.norm(ablated.logits - model.trace(corrupt_prompt).logits)) > 1e-6,
        "steer_moves_logits": float(np.linalg.norm(steered.logits - model.trace(corrupt_prompt).logits)) > 1e-6,
        "project_moves_state": float(np.linalg.norm(projected[node] - model.trace(corrupt_prompt)[node])) > 1e-8,
        "experiment_records_controls": "identity_patch" in experiment.controls,
        "experiment_has_provenance": "id" in experiment.provenance,
        "graph_has_skip_edges": any(edge.kind == "skip" for edge in graph.edges),
        "cache_reuses_clean_trace": model.trace(clean_prompt) is clean,
    }
    core = run_core_benchmarks(seed=seed)
    checks.update({f"core_{k}": v for k, v in core["checks"].items()})
    return {
        "schema": "mechcore.suite/v2",
        "passed": all(checks.values()),
        "core": core,
        "checks": checks,
        "graph": {"n_nodes": len(graph.nodes), "n_edges": len(graph.edges), "architecture": graph.architecture},
        "clean": clean.to_dict(),
        "patch": experiment.to_dict(),
        "residual": resid,
        "faithfulness": faith,
        "logit_lens": lens,
        "backends": backend_status(),
        "audit": audit_duplication(),
        "notes": [
            "MechanisticCore standardizes addressing, traces, interventions, and experiments.",
            "The graph records computational dependencies. Causal claims still need controls.",
            "Optional TransformerLens, NNsight, and JAX adapters stay unavailable unless installed.",
        ],
    }

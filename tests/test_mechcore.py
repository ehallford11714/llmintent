"""MechanisticCore graph, interventions, and LLMIntent reuse."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from llmintent.mcp import MCP_TOOLS, dispatch
from llmintent.science import interchange_intervention
from llmintent.surgery import excise_nodes, transplant_nodes
from mechcore.backends.pytorch import TorchBackend
from mechcore.core.node import NodeRef
from mechcore.interventions.ops import Ablate, Patch, Steer
from mechcore.model import ArrayModel
from mechcore.suite import run_mechcore_suite


def test_mechcore_suite_passes():
    report = run_mechcore_suite()
    assert report["passed"]
    assert report["schema"] == "mechcore.suite/v2"
    assert report["core"]["passed"]
    assert report["audit"]["n_sites"] >= 10


def test_noderef_roundtrip_and_custom_register():
    ref = NodeRef(layer=8, component="residual", tensor="post")
    parsed = NodeRef.parse(ref.key())
    assert parsed.layer == 8
    assert parsed.component == "residual"
    custom = NodeRef(component="custom", path="ssm.transition")
    assert custom.key().endswith("ssm.transition")


def test_patch_and_ablation_change_the_corrupt_trace():
    model = ArrayModel(seed=1)
    clean = model.trace("clean donor")
    node = NodeRef(layer=1, component="residual", tensor="post")
    corrupt = model.trace("corrupt prompt")
    patched = model.intervene("corrupt prompt", [Patch(target=node, source=clean[node])])
    ablated = model.intervene("corrupt prompt", [Ablate(target=node, mode="zero")])
    assert not np.allclose(patched.logits, corrupt.logits)
    assert not np.allclose(ablated.logits, corrupt.logits)


def test_surgery_and_interchange_reuse_mechcore():
    base = np.arange(6, dtype=np.float64)
    donor = np.arange(6, dtype=np.float64)[::-1]
    excised = excise_nodes(base, [1, 3], mode="zero")
    grafted = transplant_nodes(base, donor, [1, 3])
    swapped = interchange_intervention(base, donor, [1, 3])
    assert excised[1] == 0.0 and excised[3] == 0.0
    assert grafted[1] == donor[1] and grafted[3] == donor[3]
    assert np.allclose(grafted, swapped)


def test_torch_backend_trace_and_steer():
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
            self.head = nn.Linear(4, 3)

        def forward(self, x):
            h = x
            for layer in self.layers:
                h = torch.tanh(layer(h))
            return self.head(h)

    model = Tiny()
    backend = TorchBackend(model, list(model.layers), model_id="tiny")
    inputs = torch.randn(2, 4)
    clean = backend.trace(inputs, prompt="tiny")
    dirty = backend.intervene(
        inputs,
        [Steer(target=NodeRef(layer=1, component="residual", tensor="post"), direction=np.ones(4), coefficient=0.5)],
        prompt="tiny",
    )
    assert clean.logits is not None
    assert not np.allclose(clean.logits, dirty.logits)


def test_mechcore_mcp_and_agent():
    names = {t["name"] for t in MCP_TOOLS}
    assert "li_mechcore" in names
    assert dispatch("li_mechcore")["passed"]
    from llmintent.agents import run_agent

    assert run_agent("mechcore")["passed"]

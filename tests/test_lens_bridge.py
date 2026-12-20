"""Safety and interop boundaries for LLMIntent's live execution path."""

import sys
from importlib.util import find_spec

import numpy as np
import pytest
import torch

from llmintent.lens import Ablate, Model, NodeRef, Steer
from mechcore import ArrayModel, EdgePatch
from mechcore.storage.trace_store import TraceStore


def test_missing_dependency_never_substitutes_random_weights(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformer_lens.model_bridge", None)
    with pytest.raises(ImportError, match="llmintent"):
        Model.from_pretrained("gpt2")
    assert isinstance(Model.array(), ArrayModel)


@pytest.fixture(scope="module")
def setup_bridge():
    if find_spec("transformer_lens") is None:
        pytest.skip("requires llmintent[transformerlens]")
    from test_mechcore_transformerlens_live import _tiny_hf

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(913)
        hf, tok = _tiny_hf("gpt2")
        backend = Model.from_pretrained(
            "tiny-gpt2", hf_model=hf, tokenizer=tok, device="cpu"
        )
    return Model.from_transformerlens(backend.model), torch.tensor(
        [[1, 2, 6, 7], [1, 2, 4, 9]]
    )


def test_scoped_cache_and_multiple_same_site_edits(setup_bridge):
    backend, tokens = setup_bridge
    node = NodeRef(layer=0, component="attention", tensor="z", index=2, token=-1)
    name = "blocks.0.attn.hook_z"
    alias = NodeRef(component="custom", path=name, index=2, token=-1)
    clean = backend.trace(tokens, nodes=[name])
    ops = [
        Ablate(target=node),
        Steer(target=alias, direction=torch.ones(8), coefficient=0.25),
    ]
    result = backend.intervene(tokens, ops, nodes=[node])
    expected = clean[name].clone()
    expected[:, -1, 2, :] = 0.25
    torch.testing.assert_close(result[name], expected)
    assert not torch.equal(result.logits, clean.logits)
    with pytest.raises(KeyError):
        result.activation(NodeRef(layer=1, tensor="post"))
    assert len(backend.trace(tokens, nodes=[]).cache) == 0
    torch.testing.assert_close(backend(tokens), clean.logits)


def test_matched_donors_cannot_broadcast_one_scalar_across_batch(setup_bridge):
    backend, tokens = setup_bridge
    node = NodeRef(layer=0, component="mlp", subcomponent="neuron", token=-1, index=3)
    donor = backend.trace(tokens[:1], nodes=[node])
    assert donor[node].shape == (1,)
    with pytest.raises(ValueError, match="shape"):
        backend.patch(tokens, donor, [node])
    with pytest.raises(ValueError, match="at least one"):
        backend.patch(tokens, donor, [])


def test_npz_export_keeps_exact_selected_sites(setup_bridge, tmp_path):
    backend, tokens = setup_bridge
    head = NodeRef(layer=0, component="attention", tensor="z", index=1, token=2)
    raw_name = "blocks.0.attn.hook_z"
    trace = backend.intervene(tokens, [Ablate(target=head)], nodes=[head])
    snapshot = trace.to_trace([head, raw_name])
    TraceStore(root=str(tmp_path)).put("paired", snapshot)
    restored = TraceStore(root=str(tmp_path)).get("paired")
    np.testing.assert_array_equal(restored.get(head).select(), trace[head].numpy())
    np.testing.assert_array_equal(
        restored[NodeRef.parse(raw_name)], trace[raw_name].numpy()
    )
    assert restored.meta["interventions"][0]["kind"] == "ablate_zero"
    with pytest.raises(KeyError):
        restored.get(NodeRef(layer=0, component="attention", tensor="z"))


def test_no_implicit_partial_execution(setup_bridge):
    backend, tokens = setup_bridge
    node = NodeRef(layer=0, tensor="post")
    with pytest.raises(ValueError, match="native"):
        backend.trace(tokens, pos_slice=-1)
    with pytest.raises(ValueError, match="either"):
        backend.trace(tokens, nodes=[node], names_filter="blocks.0.hook_resid_post")
    with pytest.raises(NotImplementedError, match="direct_path"):
        backend.intervene(tokens, [EdgePatch(target=node)])
    with pytest.raises(ValueError, match="Unknown"):
        backend.patching("not_a_method")
    with pytest.raises(ValueError, match="requires weights"):
        Model.from_pretrained("fake", load_weights=False)

"""Compare autograd attribution to exact linear patches and direct TL hooks."""

from importlib.util import find_spec

import pytest
import torch

from mechcore import Model, NodeRef
from mechcore.attribution.lens import attribution_patch

pytestmark = pytest.mark.skipif(
    find_spec("transformer_lens") is None, reason="requires llmintent[transformerlens]"
)


@pytest.fixture()
def sample():
    from test_mechcore_transformerlens_live import _tiny_hf

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model, tok = _tiny_hf("gpt2")
        backend = Model.from_pretrained(
            "tiny-gpt2", hf_model=model, tokenizer=tok, device="cpu"
        )
    return backend, torch.tensor([[1, 8, 3, 5], [1, 7, 4, 9]])


def margin(logits):
    return (logits[:, -1, 7] - logits[:, -1, 8]).sum()


@torch.no_grad()
def test_frozen_linear_readout_matches_exact_patch(sample):
    backend, tokens = sample
    model = backend.model.original_model.requires_grad_(False)
    node = NodeRef(component="unembed", tensor="input", token=-1)
    donor = backend.trace(tokens.flip(1), nodes=[node])
    estimate = backend.attribution_patch(tokens, donor, [node], margin)[node]
    baseline = backend(tokens)
    actual = backend.patch(tokens, donor, [node], capture=[]).logits
    assert estimate.shape == donor[node].shape
    assert not estimate.requires_grad
    assert (margin(actual) - margin(baseline)).abs() > 1e-5
    torch.testing.assert_close(estimate.sum(), margin(actual) - margin(baseline))
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())


def test_independent_gradients_across_layers_and_heads(sample):
    backend, tokens = sample
    early = NodeRef(layer=0, tensor="pre", token=1)
    head = NodeRef(layer=1, component="attention", tensor="z", index=1, token=-1)
    other = NodeRef(layer=1, component="attention", tensor="z", index=2, token=-1)
    nodes = [early, head, other]
    donor = backend.trace(tokens.flip(1), nodes=nodes)
    got = attribution_patch(backend, tokens, donor, nodes, margin)
    # Compute each derivative independently using one native hook per run.
    for node, name, selection in [
        (early, "blocks.0.hook_resid_pre", (slice(None), 1)),
        (head, "blocks.1.attn.hook_z", (slice(None), -1, 1)),
        (other, "blocks.1.attn.hook_z", (slice(None), -1, 2)),
    ]:
        saved = []

        def save(value, hook, slot=saved):
            offset = torch.zeros_like(value, requires_grad=True)
            slot.append((value.detach(), offset))
            return value + offset

        logits = backend.model.run_with_hooks(tokens, fwd_hooks=[(name, save)])
        observed, offset = saved[0]
        gradient = torch.autograd.grad(margin(logits), offset)[0]
        expected = (donor.cache[name] - observed) * gradient
        assert torch.count_nonzero(got[node])
        torch.testing.assert_close(got[node], expected[selection])
    assert all(p.grad is None for p in backend.model.original_model.parameters())


def test_score_shape_and_mismatched_donors_do_not_leave_hooks(sample):
    backend, tokens = sample
    node = NodeRef(layer=0, tensor="post")
    trace = backend.trace(tokens, nodes=[node])
    hook = backend.hook_dict[backend.resolve(node).name]
    before = list(hook.fwd_hooks)
    with pytest.raises(ValueError, match="scalar"):
        attribution_patch(
            backend, tokens, trace, [node], lambda logits: logits[:, -1, 4]
        )
    with pytest.raises(ValueError, match="shape"):
        attribution_patch(backend, tokens[:1], trace, [node], margin)
    assert list(hook.fwd_hooks) == before
    torch.testing.assert_close(backend(tokens), trace.logits)

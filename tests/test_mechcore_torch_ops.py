"""Contract tests for native tensor edits, independent of downloaded weights."""

from __future__ import annotations

from collections import namedtuple

import numpy as np
import pytest
import torch
from torch import nn

from mechcore import Ablate, EdgePatch, NodeRef, Patch, Project, Resample, Steer
from mechcore.backends.pytorch import TorchBackend
from mechcore.interventions.torch_ops import apply_torch, select_torch

SITE = NodeRef(layer=0, tensor="post")


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("donor_shape", ["full", "selected", "keepdim", "vector"])
def test_head_patch_preserves_value_and_gradient_outside_slice(batch, donor_shape):
    x = (
        torch.arange(batch * 3 * 2 * 4, dtype=torch.float64)
        .reshape(batch, 3, 2, 4)
        .requires_grad_()
    )
    clean = x.detach().clone()
    donor = torch.randn(x.shape, requires_grad=True)
    ref = NodeRef(layer=0, component="attention", tensor="q", token=-1, index=1)
    selected = select_torch(ref, donor, token_axis=1, index_axis=2)
    assert selected.shape == (batch, 4)
    source = {
        "full": donor,
        "selected": selected,
        "keepdim": donor[:, -1:, 1:2, :],
        "vector": selected[0],
    }[donor_shape]
    edited = apply_torch(
        Patch(target=ref, source=source), x, token_axis=1, index_axis=2
    )
    expected = clean.clone()
    expected[:, -1, 1] = selected[0] if donor_shape == "vector" else selected
    torch.testing.assert_close(x, clean)
    torch.testing.assert_close(edited, expected)
    edited.sum().backward()
    dx = torch.ones_like(x)
    dx[:, -1, 1] = 0
    dd = torch.zeros_like(donor)
    if donor_shape == "vector":
        dd[0, -1, 1] = batch
    else:
        dd[:, -1, 1] = 1
    torch.testing.assert_close(x.grad, dx)
    torch.testing.assert_close(donor.grad, dd)


def test_pattern_layout_selects_destination_head_and_columns_only():
    pattern = torch.ones(2, 3, 5, 5)
    ref = NodeRef(layer=0, component="attention", tensor="pattern", index=2, token=1)
    edited = apply_torch(
        Ablate(target=ref, indices=(0, 1)), pattern, token_axis=2, index_axis=1
    )
    expected = pattern.clone()
    expected[:, 2, 1, :2] = 0
    torch.testing.assert_close(edited, expected)


@pytest.mark.parametrize(
    "op",
    [
        Patch(target=SITE, source=np.arange(4)[::-1], indices=(0, 2)),
        Ablate(target=SITE, mode="mean", indices=(1, 3)),
        Ablate(target=SITE, mode="mean", baseline=torch.arange(4.0)),
        Steer(target=SITE, direction=torch.arange(4.0), coefficient=0.5),
        Project(target=SITE, basis=torch.tensor([1.0, 0.0, 1.0, 0.0]), erase=False),
        Resample(
            target=SITE, donors=torch.arange(24.0).reshape(6, 4), keep=(0, 3), seed=72
        ),
    ],
)
def test_torch_ops_match_numpy_on_unselected_activations(op):
    x = torch.arange(24.0, dtype=torch.float64).reshape(2, 3, 4)
    actual = apply_torch(op, x)
    assert actual.dtype == x.dtype and actual.device == x.device
    np.testing.assert_allclose(actual.numpy(), op.apply(x.numpy()), atol=1e-10)


def test_rank_deficient_projection_does_not_erase_extra_features():
    basis = torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    x = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.bfloat16)
    op = Project(target=SITE, basis=basis)
    result = apply_torch(op, x)
    np.testing.assert_allclose(
        op.apply(x.float().numpy()), [[0.0, 2.0, 3.0]], atol=1e-10
    )
    torch.testing.assert_close(
        result.float(), torch.tensor([[0.0, 2.0, 3.0]]), atol=1e-5, rtol=0
    )
    assert result.dtype == x.dtype


def test_unsupported_or_misaligned_edits_fail_explicitly():
    x = torch.randn(2, 3, 4)
    with pytest.raises(ValueError, match="no index axis"):
        apply_torch(Ablate(target=NodeRef(layer=0, index=1)), x, index_axis=None)
    with pytest.raises(ValueError, match="cannot share"):
        select_torch(NodeRef(token=0, index=0), x, token_axis=1, index_axis=1)
    with pytest.raises(IndexError, match="out of range"):
        apply_torch(Ablate(target=NodeRef(token=-4)), x)
    with pytest.raises(ValueError, match="cannot align"):
        apply_torch(Patch(target=SITE, source=torch.randn(1, 2, 4)), x)
    with pytest.raises(NotImplementedError, match="isolation"):
        apply_torch(EdgePatch(target=SITE, source=x), x)


Packed = namedtuple("Packed", "hidden metadata")


class Block(nn.Module):
    def forward(self, x):
        return Packed(2 * x, "retained")


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()
        self.readout = nn.Identity()

    def forward(self, inputs, *, offset=0):
        packed = self.block(inputs)
        assert packed.metadata == "retained"
        return {"logits": self.readout(packed.hidden + offset)}


def test_hook_composition_matches_direct_edit_and_preserves_autograd():
    model = Tiny()
    engine = TorchBackend(model, [model.block, model.readout])
    x = torch.randn(2, 3, 4, requires_grad=True)
    target = NodeRef(layer=0, token=1, index=2)
    edits = [Ablate(target=target), Steer(target=target, direction=torch.arange(4.0))]
    logits, cache = engine.run_with_cache({"inputs": x}, edits, layers=[0], offset=5)
    assert list(cache) == [SITE.key()]
    expected = (2 * x).detach()
    expected[:, 1, 2] = 2
    torch.testing.assert_close(cache[SITE.key()], expected)
    torch.testing.assert_close(logits, expected + 5)
    dx, dh = torch.autograd.grad(logits.sum(), (x, cache[SITE.key()]))
    expected_grad = torch.full_like(x, 2)
    expected_grad[:, 1, 2] = 0
    torch.testing.assert_close(dx, expected_grad)
    torch.testing.assert_close(dh, torch.ones_like(expected))
    control, empty = engine.run_with_cache(x, layers=[])
    assert empty == {}
    torch.testing.assert_close(control, model(x)["logits"])


def test_snapshot_restores_modes_and_hooks_even_on_failure():
    model = Tiny().train()
    model.block.eval()
    engine = TorchBackend(model, [model.block, model.readout])
    x = torch.randn(2, 3, 4)
    existing = model.block.register_forward_hook(lambda *args: None)
    try:
        with pytest.raises(IndexError):
            engine.intervene(x, [Ablate(target=NodeRef(layer=0, token=99))])
        assert model.training and model.readout.training and not model.block.training
        assert list(model.block._forward_hooks) == [existing.id]
        assert not model.readout._forward_hooks
        snapshot = engine.trace(x)
        np.testing.assert_allclose(snapshot.logits, (x * 2).numpy())
        assert model.training and not model.block.training
        assert [site["anchor"] for site in engine.identify()["sites"]] == list(
            snapshot.states
        )
    finally:
        existing.remove()


def test_missing_layers_and_unsupported_sites_cannot_succeed_silently():
    model = Tiny()
    engine = TorchBackend(model, [model.block, nn.Identity()])
    x = torch.randn(2, 4)
    with pytest.raises(ValueError, match="explicit layer"):
        engine.intervene(x, [Ablate(target=NodeRef())])
    with pytest.raises(ValueError, match="residual"):
        engine.intervene(x, [Ablate(target=NodeRef(layer=0, component="attention"))])
    with pytest.raises(ValueError, match="no token axis"):
        engine.intervene(x, [Ablate(target=NodeRef(layer=0, token=0))])
    with pytest.raises(RuntimeError, match="did not execute"):
        engine.intervene(x, [Ablate(target=NodeRef(layer=1))])


def test_neuron_patch_and_steer_disambiguate_batch_equal_to_width():
    x = torch.zeros(4, 3, 4)
    target = NodeRef(layer=0, component="mlp", tensor="post", token=-1, index=1)
    values = torch.arange(4.0)
    patched = apply_torch(Patch(target=target, source=values), x)
    steered = apply_torch(Steer(target=target, direction=values), x)
    torch.testing.assert_close(patched[:, -1, 1], values)
    torch.testing.assert_close(steered[:, -1, 1], torch.ones(4))
    with pytest.raises(ValueError, match="duplicate"):
        apply_torch(Ablate(target=SITE, indices=(3, -1)), x)


def test_snapshot_does_not_copy_back_to_input():
    model = nn.Identity()
    engine = TorchBackend(model, [model])
    x = torch.ones(1, 2, 3, dtype=torch.float64)
    snapshot = engine.trace(x)
    snapshot.logits[0, 0, 0] = 8
    snapshot[SITE][0, 0, 1] = 9
    torch.testing.assert_close(x, torch.ones_like(x))

"""Hook registry contracts. No TransformerLens installation or downloads needed."""

from types import SimpleNamespace

import pytest

from mechcore.backends.tl_sites import available_sites, resolve_site
from mechcore.core.node import NodeRef


def model_with(*names, **cfg):
    hooks = {name: SimpleNamespace(name=name) for name in names}
    return SimpleNamespace(hook_dict=hooks, cfg=SimpleNamespace(**cfg))


@pytest.mark.parametrize(
    ("ref", "expected", "axes"),
    [
        (NodeRef(component="embed"), "hook_embed", (1, 2, 3)),
        (NodeRef(component="unembed", tensor="logits"), "hook_unembed", (1, 2, 3)),
        (NodeRef(2), "blocks.2.hook_resid_post", (1, 2, 3)),
        (NodeRef(2, tensor="pre"), "blocks.2.hook_in", (1, 2, 3)),
        (NodeRef(2, tensor="mid"), "blocks.2.hook_resid_mid", (1, 2, 3)),
        (NodeRef(2, "attention"), "blocks.2.hook_attn_out", (1, None, 3)),
        (
            NodeRef(2, "attention", "head", 1, token=3),
            "blocks.2.attn.hook_z",
            (1, 2, 4),
        ),
        (NodeRef(2, "attention", index=1), "blocks.2.attn.o.hook_in", (1, 2, 4)),
        (NodeRef(2, "attention", tensor="q"), "blocks.2.attn.q.hook_out", (1, 2, 4)),
        (NodeRef(2, "attention", "k"), "blocks.2.attn.hook_k", (1, 2, 4)),
        (
            NodeRef(2, "attention", tensor="rot_k"),
            "blocks.2.attn.hook_rot_k",
            (1, 2, 4),
        ),
        (
            NodeRef(2, "attention", tensor="pattern"),
            "blocks.2.attn.hook_pattern",
            (2, 1, 4),
        ),
        (
            NodeRef(2, "attention", tensor="scores"),
            "blocks.2.attn.hook_attn_scores",
            (2, 1, 4),
        ),
        (NodeRef(2, "mlp", "neuron", 6), "blocks.2.mlp.hook_post", (1, 2, 3)),
        (
            NodeRef(2, "mlp", tensor="pre_linear"),
            "blocks.2.mlp.hook_pre_linear",
            (1, 2, 3),
        ),
        (NodeRef(2, "mlp"), "blocks.2.hook_mlp_out", (1, None, 3)),
    ],
)
def test_semantic_sites_and_axes(ref, expected, axes):
    model = model_with(expected)
    site = resolve_site(model, ref)
    assert site.name == expected
    assert (site.token_axis, site.index_axis, site.rank) == axes
    assert (
        resolve_site(model, expected)
        == resolve_site(model, NodeRef.parse(expected))
        == site
    )
    site.validate(SimpleNamespace(ndim=site.rank))
    with pytest.raises(ValueError, match="rank"):
        site.validate(SimpleNamespace(ndim=site.rank - 1))


def test_alias_priority_and_canonical_identity():
    canonical = "blocks.1.ln1_post.hook_out"
    alias = "blocks.1.hook_attn_out"
    model = model_with("blocks.1.attn.hook_out", canonical)
    model.hook_dict[alias] = model.hook_dict[canonical]
    site = resolve_site(model, NodeRef(1, "attention"))
    assert site.name == alias
    assert site.canonical_name == canonical
    assert [s.name for s in available_sites(model)] == sorted(model.hook_dict)


@pytest.mark.parametrize(
    ("name", "flag"),
    [
        ("blocks.2.hook_mlp_in", "use_hook_mlp_in"),
        ("blocks.2.attn.hook_q_input", "use_split_qkv_input"),
        ("blocks.2.hook_attn_in", "use_attn_in"),
        ("blocks.2.attn.hook_result", "use_attn_result"),
    ],
)
def test_gated_sites_are_listed_with_an_actionable_error(name, flag):
    model = model_with(name, **{flag: False})
    (site,) = available_sites(model)
    assert not site.enabled and site.required_flag == flag
    with pytest.raises(ValueError, match=f"set_{flag}"):
        resolve_site(model, name)
    assert not getattr(model.cfg, flag)
    setattr(model.cfg, flag, True)
    assert resolve_site(model, name).enabled


def test_unknown_raw_hooks_require_whole_tensor_edits():
    name = "blocks.3.mixer.hook_scan"
    model = model_with(name)
    assert resolve_site(model, name).token_axis is None
    with pytest.raises(ValueError, match="token axis"):
        resolve_site(model, NodeRef(component="custom", path=name, token=1))
    with pytest.raises(ValueError, match="index axis"):
        resolve_site(model, NodeRef(component="custom", path=name, index=0))


@pytest.mark.parametrize(
    "node",
    [
        NodeRef(),
        NodeRef(-1),
        NodeRef(0, "embed"),
        NodeRef(0, step=1),
        NodeRef(0, expert=0),
        NodeRef(0, modality="audio"),
        NodeRef(0, "attention", tensor="mask"),
        NodeRef(0, "mlp", "neuron", tensor="input"),
        NodeRef(0, "mlp", index=1),
        NodeRef(0, "attention", "k", tensor="q"),
        NodeRef(0, path="blocks.0.hook_resid_post"),
    ],
)
def test_invalid_selectors_never_expand_to_a_whole_layer(node):
    model = model_with("blocks.0.hook_resid_post", "blocks.0.hook_mlp_out")
    with pytest.raises(ValueError):
        resolve_site(model, node)


def test_missing_alias_never_substitutes_a_different_tensor():
    model = model_with(
        "blocks.0.ln2.hook_in", "blocks.0.attn.q.hook_in", "blocks.0.mlp.in.hook_out"
    )
    for node in (
        NodeRef(0, tensor="mid"),
        NodeRef(0, "attention", tensor="q_input"),
        NodeRef(0, "mlp", tensor="pre"),
        "unknown.hook_q",
    ):
        with pytest.raises(KeyError, match="No registered hook"):
            resolve_site(model, node)


@pytest.mark.parametrize("pos_dim", [2, -2])
def test_mla_position_override_preserves_physical_head_axis(pos_dim):
    model = model_with("blocks.0.attn.hook_k")
    model.hook_dict["blocks.0.attn.hook_k"].pos_dim = pos_dim
    site = resolve_site(model, NodeRef(0, "attention", tensor="k", token=5, index=1))
    assert (site.token_axis, site.index_axis, site.rank) == (2, 1, 4)


def test_respect_explicit_position_metadata_on_unfamiliar_sites():
    name = "blocks.0.mixer.hook_ssm_state"
    model = model_with(name)
    model.hook_dict[name].pos_dim = 2
    site = resolve_site(model, NodeRef(component="custom", path=name, token=3))
    assert site.token_axis == 2 and site.index_axis is None
    site.validate(SimpleNamespace(ndim=4))
    with pytest.raises(ValueError, match="position axis"):
        site.validate(SimpleNamespace(ndim=2))


def test_sparse_mlp_never_addresses_a_hidden_feature_as_a_neuron():
    name = "blocks.0.mlp.hook_out"
    gate = "blocks.0.mlp.gate.hook_out"
    model = model_with(name, gate)
    model.hook_dict[gate].tokens_flattened = True
    model.hook_dict["blocks.0.mlp.hook_post"] = model.hook_dict[name]
    with pytest.raises(ValueError, match="neuron axis"):
        resolve_site(model, NodeRef(0, "mlp", "neuron", 3))
    assert resolve_site(model, gate).token_axis is None
    with pytest.raises(ValueError, match="token axis"):
        resolve_site(model, NodeRef(component="custom", path=gate, token=0))


def test_mla_z_without_physical_metadata_never_guesses_head_count():
    model = model_with("blocks.0.attn.hook_z", "blocks.0.attn.hook_kv_latent")
    assert resolve_site(model, "blocks.0.attn.hook_z").index_axis is None
    with pytest.raises(ValueError, match="index axis"):
        resolve_site(model, NodeRef(0, "attention", tensor="z", index=0))

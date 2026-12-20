"""Numerical parity with real TransformerLens on two offline, random-weight models."""

from __future__ import annotations

from importlib.util import find_spec

import pytest
import torch

from mechcore import Ablate, Model, NodeRef

pytestmark = pytest.mark.skipif(
    find_spec("transformer_lens") is None, reason="requires llmintent[transformerlens]"
)


def _tiny_hf(family):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        LlamaConfig,
        LlamaForCausalLM,
        PreTrainedTokenizerFast,
    )

    # Use different dimensions for position, query heads, KV heads and head width.
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + [f"w{i}" for i in range(28)]
    raw = Tokenizer(WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token=vocab[0],
        bos_token=vocab[1],
        eos_token=vocab[2],
        unk_token=vocab[3],
    )
    shared = {
        "vocab_size": len(vocab),
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "attn_implementation": "eager",
        "use_cache": False,
    }
    if family == "gpt2":
        cfg = GPT2Config(
            **shared,
            n_layer=2,
            n_embd=32,
            n_head=4,
            n_positions=32,
            n_inner=64,
            architectures=["GPT2LMHeadModel"],
        )
        return GPT2LMHeadModel(cfg).eval(), tokenizer
    cfg = LlamaConfig(
        **shared,
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        intermediate_size=64,
        architectures=["LlamaForCausalLM"],
    )
    return LlamaForCausalLM(cfg).eval(), tokenizer


@pytest.fixture(scope="module")
def tokens():
    return torch.tensor([[1, 4, 6, 8, 10], [1, 5, 7, 9, 11]])


@pytest.fixture(scope="module", params=["gpt2", "llama"])
def setup_model(request, tokens):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(117)
        hf_model, tokenizer = _tiny_hf(request.param)
        # TransformerBridge installs wrappers in the supplied HF model in place.
        with torch.no_grad():
            reference = hf_model(input_ids=tokens).logits.clone()
        backend = Model.from_pretrained(
            f"tiny-{request.param}",
            hf_model=hf_model,
            tokenizer=tokenizer,
            device="cpu",
        )
        return backend, reference


def test_hf_and_native_cache_match(setup_model, tokens):
    from transformer_lens.ActivationCache import ActivationCache
    from transformer_lens.model_bridge import TransformerBridge

    backend, hf_logits = setup_model
    assert isinstance(backend.model, TransformerBridge)
    logits, native = backend.model.run_with_cache(tokens)
    result = backend.trace(tokens)
    torch.testing.assert_close(result.logits, hf_logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(result.logits, logits)
    assert isinstance(result.cache, ActivationCache)
    torch.testing.assert_close(result.cache.decompose_resid(), native.decompose_resid())
    torch.testing.assert_close(
        result.cache.stack_head_results(), native.stack_head_results()
    )
    torch.testing.assert_close(
        result.activation(NodeRef(layer=0, tensor="post")),
        native["blocks.0.hook_resid_post"],
    )
    torch.testing.assert_close(
        result.activation(NodeRef(layer=1, component="mlp")),
        native["blocks.1.hook_mlp_out"],
    )


@pytest.mark.parametrize("site", ["q", "k", "v", "z", "pattern"])
def test_attention_selection_and_ablation_match_native_hook(setup_model, tokens, site):
    backend, _ = setup_model
    name = f"blocks.0.attn.hook_{site}"
    node = NodeRef(layer=0, component="attention", tensor=site, token=3, index=1)
    # Patterns are [batch, head, query, key]. The other hooks use [batch, pos, head, d_head].
    selection = (slice(None), 1, 3) if site == "pattern" else (slice(None), 3, 1)

    def zero_one_head(value, hook):
        edited = value.clone()
        edited[selection] = 0
        return edited

    logits, cache = backend.model.run_with_cache(tokens, names_filter=[name])
    expected = backend.model.run_with_hooks(tokens, fwd_hooks=[(name, zero_one_head)])
    torch.testing.assert_close(
        backend.trace(tokens, nodes=[node]).activation(node), cache[name][selection]
    )
    result = backend.intervene(tokens, [Ablate(target=node)], nodes=[node])
    torch.testing.assert_close(result.logits, expected)
    assert torch.count_nonzero(result.activation(node)) == 0
    assert not torch.equal(expected, logits)
    torch.testing.assert_close(backend.model(tokens), logits)


def test_local_checkpoint_roundtrip(tmp_path, tokens):
    # Exercise the actual checkpoint and tokenizer load path, offline.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82)
        hf_model, tokenizer = _tiny_hf("gpt2")
        hf_model.save_pretrained(tmp_path)
        tokenizer.save_pretrained(tmp_path)
        backend = Model.from_pretrained(str(tmp_path), device="cpu")
    expected = hf_model(input_ids=tokens).logits
    torch.testing.assert_close(
        backend.trace(tokens).logits, expected, rtol=1e-5, atol=1e-5
    )
    text = "w0 w2 w4 w6"
    torch.testing.assert_close(backend.trace(text).logits, backend.model(text))


def test_joint_patch_and_identity_control(setup_model, tokens):
    backend, _ = setup_model
    residual = NodeRef(layer=0, tensor="pre", token=2)
    head = NodeRef(layer=1, component="attention", tensor="z", token=3, index=1)
    nodes = [residual, head]
    donor = backend.trace(tokens.flip(0), nodes=nodes)
    recipient = backend.trace(tokens, nodes=nodes)
    identity = backend.patch(tokens, recipient, nodes)
    torch.testing.assert_close(identity.logits, recipient.logits)

    def patch_residual(value, hook):
        edited = value.clone()
        edited[:, 2] = donor.cache["blocks.0.hook_resid_pre"][:, 2]
        return edited

    def patch_head(value, hook):
        edited = value.clone()
        edited[:, 3, 1] = donor.cache["blocks.1.attn.hook_z"][:, 3, 1]
        return edited

    expected = backend.model.run_with_hooks(
        tokens,
        fwd_hooks=[
            ("blocks.0.hook_resid_pre", patch_residual),
            ("blocks.1.attn.hook_z", patch_head),
        ],
    )
    actual = backend.patch(tokens, donor, nodes, capture=nodes)
    assert not torch.equal(expected, recipient.logits)
    torch.testing.assert_close(actual.logits, expected)
    for node in nodes:
        torch.testing.assert_close(actual.activation(node), donor.activation(node))


def test_sweep_reports_per_example_effects(setup_model, tokens):
    from transformer_lens.patching import get_act_patch_resid_pre

    backend, _ = setup_model
    donor = backend.trace(tokens.flip(0))

    def metric(logits):
        return logits[:, -1, 4] - logits[:, -1, 5]

    kwargs = {"baseline": True, "reduce": "none"}
    expected = get_act_patch_resid_pre(
        backend.model, tokens, donor.cache, metric, **kwargs
    )
    actual = backend.patching(
        "get_act_patch_resid_pre", tokens, donor.cache, metric, **kwargs
    )
    assert actual.values.shape == (2, tokens.shape[1], tokens.shape[0])
    torch.testing.assert_close(actual.effect(), expected.effect())
    torch.testing.assert_close(
        actual.bootstrap_ci(n_resamples=32, seed=42),
        expected.bootstrap_ci(n_resamples=32, seed=42),
    )
    # Compare a grid cell with an independent single-site edit.
    node = NodeRef(layer=1, tensor="pre", token=3)
    single = backend.patch(tokens, donor, [node])
    torch.testing.assert_close(actual.values[1, 3], metric(single.logits))


def test_gradients_and_backward_cache_match_native(setup_model, tokens):
    backend, _ = setup_model
    name = "blocks.0.hook_resid_pre"
    node = NodeRef(layer=0, tensor="pre", token=1)

    def zero_token(value, hook):
        edited = value.clone()
        edited[:, 1] = 0
        return edited

    weight = backend.model.original_model.get_input_embeddings().weight
    native = backend.model.run_with_hooks(tokens, fwd_hooks=[(name, zero_token)])
    actual = backend.intervene(tokens, [Ablate(target=node)], nodes=[node])
    expected_grad = torch.autograd.grad(native[:, -1, 4].sum(), weight)[0]
    actual_grad = torch.autograd.grad(actual.logits[:, -1, 4].sum(), weight)[0]
    assert torch.count_nonzero(expected_grad) > 0
    torch.testing.assert_close(actual_grad, expected_grad)
    kwargs = {"names_filter": [name], "incl_bwd": True, "return_type": "loss"}
    try:
        loss, expected = backend.model.run_with_cache(tokens, **kwargs)
        backend.model.zero_grad(set_to_none=True)
        measured, cache = backend.run_with_cache(tokens, **kwargs)
        torch.testing.assert_close(loss, measured)
        torch.testing.assert_close(cache[name + "_grad"], expected[name + "_grad"])
    finally:
        backend.model.zero_grad(set_to_none=True)


def test_generation_with_and_without_kv_cache(setup_model, tokens):
    backend, _ = setup_model
    kwargs = {
        "max_new_tokens": 2,
        "do_sample": False,
        "stop_at_eos": False,
        "verbose": False,
    }
    expected = backend.model.generate(tokens, use_past_kv_cache=False, **kwargs)
    actual = backend.generate(tokens, use_past_kv_cache=True, **kwargs)
    assert actual.shape == (tokens.shape[0], tokens.shape[1] + 2)
    torch.testing.assert_close(actual, expected)


def test_paired_experiment_mismatch_is_identity_for_reversed_batch(setup_model, tokens):
    from llmintent.lens_experiment import paired_patch_experiment

    backend, _ = setup_model
    report = paired_patch_experiment(
        backend,
        tokens,
        tokens.flip(0).contiguous(),
        [NodeRef(layer=1, tensor="post", token=-1)],
        score=lambda logits: logits[:, -1, 3] - logits[:, -1, 4],
        n_boot=50,
    )
    assert len(report["rows"]) == 2
    assert report["identity_max_abs_delta"] < 1e-5
    # Opposite effects on the two examples can average to zero. Check each row.
    for row in report["rows"]:
        assert row["matched"] == pytest.approx(row["clean"], abs=1e-5)
        assert row["mismatch"] == pytest.approx(row["corrupt"], abs=1e-5)
        assert abs(row["matched_effect"]) > 1e-5
    assert report["matched_effect"]["mean"] == pytest.approx(
        report["matched_minus_mismatch"], abs=1e-5
    )


@pytest.mark.parametrize("component", ["q", "v"])
@torch.no_grad()
def test_direct_path_sweep_restores_attention_config(setup_model, tokens, component):
    from transformer_lens.patching import get_act_patch_direct_path

    backend, _ = setup_model
    site = "blocks.0.attn.hook_z"
    donor = backend.trace(tokens.flip(0), nodes=[site])
    recipient = backend.trace(tokens, nodes=[site])
    before = backend.cfg.use_split_qkv_input

    def metric(logits):
        return logits[0, -1, 6]

    args = tokens, donor.cache, recipient.cache, metric
    kwargs = {"src_layer": 0, "src_head": 1, "component": component, "verbose": False}
    expected = get_act_patch_direct_path(backend.model, *args, **kwargs)
    actual = backend.patching("get_act_patch_direct_path", *args, **kwargs)
    destinations = backend.cfg.n_heads
    if component == "v":
        destinations = backend.cfg.n_key_value_heads or destinations
    assert actual.shape == (2, destinations)
    # Only later blocks are downstream. The first row is a placeholder.
    assert torch.count_nonzero(actual[0]) == 0
    assert not torch.equal(actual[1], metric(recipient.logits).expand_as(actual[1]))
    torch.testing.assert_close(actual, expected)
    assert backend.cfg.use_split_qkv_input == before
    torch.testing.assert_close(backend(tokens), recipient.logits)


def test_error_does_not_leak_hooks_or_remove_outer_hooks(setup_model, tokens):
    backend, _ = setup_model
    baseline = backend(tokens)

    def zero_block(value, hook):
        return torch.zeros_like(value)

    bad = NodeRef(layer=1, component="attention", tensor="v", index=99)
    with backend.hooks(fwd_hooks=[("blocks.0.hook_resid_post", zero_block)]):
        outer = backend(tokens)
        assert not torch.equal(outer, baseline)
        with pytest.raises(IndexError):
            backend.intervene(tokens, [Ablate(target=bad)], nodes=[bad])
        torch.testing.assert_close(backend(tokens), outer)
    torch.testing.assert_close(backend(tokens), baseline)

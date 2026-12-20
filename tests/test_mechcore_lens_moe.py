"""Offline DeepSeek V3 checks for MLA axes and sparse layer boundaries."""

from importlib.util import find_spec

import pytest
import torch

from mechcore import Ablate, Model, NodeRef

pytestmark = pytest.mark.skipif(
    find_spec("transformer_lens") is None, reason="requires llmintent[transformerlens]"
)


@pytest.fixture(scope="module")
def deepseek():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import (
        DeepseekV3Config,
        DeepseekV3ForCausalLM,
        PreTrainedTokenizerFast,
    )

    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + [f"w{i}" for i in range(28)]
    raw = Tokenizer(WordLevel({w: i for i, w in enumerate(vocab)}, unk_token="<unk>"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token=vocab[0],
        bos_token=vocab[1],
        eos_token=vocab[2],
        unk_token=vocab[3],
    )
    # A dense layer followed by a sparse layer, with deliberately distinct
    # numbers of heads, positions and feature channels.
    config = DeepseekV3Config(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=64,
        moe_intermediate_size=16,
        n_shared_experts=1,
        n_routed_experts=4,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        num_mtp_layers=0,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=8,
        use_cache=False,
        max_position_embeddings=32,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        architectures=["DeepseekV3ForCausalLM"],
    )
    tokens = torch.tensor([[1, 4, 5, 6, 8], [1, 4, 5, 6, 7]])
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(14)
        hf = DeepseekV3ForCausalLM(config).eval()
        hf_logits = hf(input_ids=tokens).logits.clone()
        backend = Model.from_pretrained(
            "tiny-deepseek", hf_model=hf, tokenizer=tokenizer, device="cpu"
        )
    return backend, tokens, hf_logits


@torch.no_grad()
def test_deepseek_logits_and_moe_guardrails(deepseek):
    backend, tokens, hf_logits = deepseek
    result = backend.trace(tokens)
    torch.testing.assert_close(result.logits, hf_logits, atol=1e-5, rtol=1e-5)
    neuron = NodeRef(0, "mlp", "neuron", index=7, token=4)
    torch.testing.assert_close(
        result[neuron], result.cache["blocks.0.mlp.hook_post"][:, 4, 7]
    )
    with pytest.raises(ValueError, match="neuron axis"):
        result.activation(NodeRef(1, "mlp", "neuron", index=7))
    # The sparse layer's router can flatten [batch, pos] to one axis. Whole
    # router capture is valid. A position selector would address experts.
    gate = "blocks.1.mlp.gate.hook_out"
    torch.testing.assert_close(result[gate], result.cache[gate])
    with pytest.raises(ValueError, match="token axis"):
        backend.resolve(NodeRef(component="custom", path=gate, token=0))


@pytest.mark.parametrize("kind", ["q", "k", "v", "pattern"])
@torch.no_grad()
def test_deepseek_mla_matches_native_head_edit(deepseek, kind):
    backend, tokens, _ = deepseek
    target = NodeRef(layer=0, component="attention", tensor=kind, index=1, token=4)
    name = f"blocks.0.attn.hook_{kind}"
    logits, cache = backend.model.run_with_cache(tokens, names_filter=[name])
    assert cache[name].shape[:3] == (2, 4, 5)
    torch.testing.assert_close(
        backend.trace(tokens, nodes=[target])[target], cache[name][:, 1, 4]
    )

    def zero_head(value, hook):
        result = value.clone()
        result[:, 1, 4] = 0
        return result

    expected = backend.model.run_with_hooks(tokens, fwd_hooks=[(name, zero_head)])
    edited = backend.intervene(tokens, [Ablate(target=target)], nodes=[target])
    torch.testing.assert_close(edited.logits, expected)
    assert torch.count_nonzero(edited[target]) == 0
    assert not torch.equal(expected, logits)


@torch.no_grad()
def test_deepseek_z_matches_weighted_values_and_native_intervention(deepseek):
    backend, tokens, _ = deepseek
    trace = backend.trace(tokens)
    name = "blocks.0.attn.hook_z"
    # A view split by rotary dimension can have the right element count and
    # the wrong number of heads. Use the mathematical definition as the oracle.
    expected = (
        trace.cache["blocks.0.attn.hook_pattern"] @ trace.cache["blocks.0.attn.hook_v"]
    ).transpose(1, 2)
    assert expected.shape == (2, 5, 4, 8)
    torch.testing.assert_close(trace[name], trace.cache[name])
    torch.testing.assert_close(trace[NodeRef(0, "attention", tensor="z")], expected)
    target = NodeRef(0, "attention", tensor="z", token=4, index=1)
    torch.testing.assert_close(trace[target], expected[:, 4, 1])

    def zero_head(value, hook):
        result = value.reshape_as(expected).clone()
        result[:, 4, 1] = 0
        return result.reshape_as(value)

    native = backend.model.run_with_hooks(tokens, fwd_hooks=[(name, zero_head)])
    edited = backend.intervene(tokens, [Ablate(target=target)], nodes=[target])
    torch.testing.assert_close(edited.logits, native)
    assert torch.count_nonzero(edited[target]) == 0
    assert not torch.equal(edited.logits, trace.logits)
    with pytest.raises(IndexError):
        trace.activation(NodeRef(0, "attention", tensor="z", index=4))

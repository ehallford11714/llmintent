"""Offline smoke matrix across supported HF model families.

For each family, compare to the HF model before TL wraps it. Hook comparisons
use native names and explicit indexing, independent of MechCore's resolver.
"""

from importlib.util import find_spec

import pytest
import torch

from llmintent.lens import Ablate, NodeRef, lens_from_bundle
from llmintent.models import ModelBundle

pytestmark = pytest.mark.skipif(
    find_spec("transformer_lens") is None, reason="requires llmintent[transformerlens]"
)


@pytest.mark.parametrize(
    "family",
    [
        "Qwen2",
        "Qwen3",
        "Mistral",
        "Gemma",
        "Gemma2",
        "Gemma3",
        "Phi3",
        "Olmo2",
        "SmolLM3",
        "GPTNeoX",
    ],
)
@torch.no_grad()
def test_tiny_family(family):
    import transformers as hf
    from test_mechcore_transformerlens_live import _tiny_hf

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(203)
        _, tokenizer = _tiny_hf("gpt2")
        model_cls = getattr(hf, family + "ForCausalLM")
        config_cls = getattr(
            hf, ("Gemma3Text" if family == "Gemma3" else family) + "Config"
        )
        options = (
            {} if family == "GPTNeoX" else {"num_key_value_heads": 2, "head_dim": 8}
        )
        config = config_cls(
            vocab_size=len(tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            attn_implementation="eager",
            use_cache=False,
            architectures=[model_cls.__name__],
            **options,
        )
        model = model_cls(config).eval()
        tokens = torch.tensor([[1, 7, 5, 8, 9], [1, 5, 7, 9, 11]])
        hf_logits = model(input_ids=tokens).logits.clone()
        bundle = ModelBundle(
            f"tiny-{family.lower()}", tokenizer, model, torch.device("cpu"), True, 2
        )
        backend = lens_from_bundle(bundle)
    reference, cache = backend.model.run_with_cache(tokens)
    torch.testing.assert_close(reference, hf_logits, rtol=1e-5, atol=1e-5)
    full = backend.trace(tokens)
    torch.testing.assert_close(full.logits, reference)

    for tensor in ("q", "k", "v", "z", "pattern"):
        node = NodeRef(layer=0, component="attention", tensor=tensor, index=1, token=3)
        name = f"blocks.0.attn.hook_{tensor}"
        selection = (slice(None), 1, 3) if tensor == "pattern" else (slice(None), 3, 1)
        torch.testing.assert_close(full[node], cache[name][selection])

        def zero(value, hook, selected=selection):
            edited = value.clone()
            edited[selected] = 0
            return edited

        expected = backend.model.run_with_hooks(tokens, fwd_hooks=[(name, zero)])
        result = backend.intervene(tokens, [Ablate(target=node)], nodes=[node])
        torch.testing.assert_close(result.logits, expected)
        assert torch.count_nonzero(result[node]) == 0
    torch.testing.assert_close(backend(tokens), reference)

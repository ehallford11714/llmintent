"""Offline trained copy-task check. Run with python -m llmintent.lens_demo."""

from __future__ import annotations

import json
from importlib.metadata import version
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import cross_entropy

from llmintent.lens import Model, NodeRef, paired_patch_experiment


def run_copy_check(seed: int = 117) -> dict:
    """Train, save and reload a tiny GPT-2, then test aligned and wrong donors."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + [f"w{i}" for i in range(28)]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({w: i for i, w in enumerate(vocab)}, unk_token=vocab[3])
        ),
        pad_token=vocab[0],
        bos_token=vocab[1],
        eos_token=vocab[2],
        unk_token=vocab[3],
    )
    config = GPT2Config(
        vocab_size=32,
        n_layer=2,
        n_embd=32,
        n_head=4,
        n_positions=16,
        n_inner=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        use_cache=False,
        attn_pdrop=0.0,
        embd_pdrop=0.0,
        resid_pdrop=0.0,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = GPT2LMHeadModel(config).train()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        # Predict the second token after a distractor and a fixed query.
        for _ in range(120):
            x = torch.tensor([[1, 0, 0, 12]]).repeat(32, 1)
            x[:, 1] = torch.randint(4, 12, (32,))
            x[:, 2] = torch.randint(13, 26, (32,))
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(model(input_ids=x).logits[:, -1], x[:, 1])
            loss.backward()
            opt.step()
        model.eval()

        clean = torch.tensor(
            [
                [1, target, distractor, 12]
                for target in range(4, 12)
                for distractor in range(26, 32)
            ]
        )
        corrupt = clean.clone()
        corrupt[:, 1] = 4 + (clean[:, 1] - 4 + 1) % 8
        with TemporaryDirectory() as path:
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            backend = Model.from_pretrained(path, device="cpu")
            backend.model_id = "tiny-gpt2-copy"

    def margin(logits):
        rows = torch.arange(len(clean))
        return logits[rows, -1, clean[:, 1]] - logits[rows, -1, corrupt[:, 1]]

    node = NodeRef(layer=0, tensor="pre", token=1)
    with torch.no_grad():
        # Rank layer/head pairs at the query on familiar distractors only.
        # Use a different set of distractors for the reported measurements.
        search_clean, search_corrupt = clean.clone(), corrupt.clone()
        search_clean[:, 2] -= 13
        search_corrupt[:, 2] -= 13
        cache = backend.trace(
            search_clean, nodes=[f"blocks.{i}.attn.hook_z" for i in range(2)]
        ).cache
        grid = backend.patching(
            "get_act_patch_attn_head_out_by_pos",
            search_corrupt,
            cache,
            lambda logits: margin(logits).mean(),
        )
        layer, head = divmod(int(grid[:, -1].argmax()), config.n_head)
        candidate = NodeRef(
            layer=layer, component="attention", tensor="z", token=-1, index=head
        )
        head_control = paired_patch_experiment(
            backend, clean, corrupt, [candidate], margin, seed=seed
        )

        reference = model(input_ids=clean).logits
        donor = backend.trace(clean, nodes=[node])
        base = backend.trace(corrupt, nodes=[])
        patched = backend.patch(corrupt, donor, [node], capture=[])
        control = paired_patch_experiment(
            backend, clean, corrupt, [node], margin, seed=seed
        )

        def correct(logits):
            return int((logits[:, -1].argmax(-1) == clean[:, 1]).sum())

        result = {
            "query_head": candidate.key(),
            "head_average_margin_gain": head_control["matched_effect"]["mean"],
            "head_matched_minus_mismatch": head_control["matched_minus_mismatch"],
            "head_identity_max_abs_delta": head_control["identity_max_abs_delta"],
            "seed": seed,
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
            "transformer_lens": version("transformer-lens"),
            "pairs": len(clean),
            "clean_correct": correct(donor.logits),
            "corrupt_correct_against_clean": correct(base.logits),
            "patched_correct": correct(patched.logits),
            "hf_max_abs_error": (donor.logits - reference).abs().max().item(),
            "patch_vs_clean_max_abs_error": (patched.logits - donor.logits)
            .abs()
            .max()
            .item(),
            "identity_max_abs_delta": control["identity_max_abs_delta"],
            "average_margin_gain": control["matched_effect"]["mean"],
            "matched_minus_mismatch": control["matched_minus_mismatch"],
        }
        result["passed"] = (
            result["clean_correct"] >= 0.9 * len(clean)
            and result["patched_correct"] == result["clean_correct"]
            and result["hf_max_abs_error"] < 1e-5
            and result["patch_vs_clean_max_abs_error"] < 1e-5
            and result["head_identity_max_abs_delta"] < 1e-5
            and result["identity_max_abs_delta"] < 1e-5
            and result["matched_minus_mismatch"] > 0
        )
        return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    report = run_copy_check()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)

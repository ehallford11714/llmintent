"""Compare the standalone binary with independent, offline Transformers models.

Pass local directories to test real checkpoints, or omit them for four seeded
sharded models. Only this comparison script needs Python and Transformers.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, LlamaConfig, Qwen2Config, Qwen3Config


@torch.inference_mode()
def check(engine, device, path, model=None):
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
        )
        text = "The capital of France is"
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        ids = tokenizer.encode(text, add_special_tokens=False)
        source = {"text": text}
    else:
        ids = [1, 2, 3, 4, 1]
        source = {"token_ids": ids}
        model.save_pretrained(path, max_shard_size="8KB")
    model.eval()
    request = dict(source, logits=True, hidden=True, max_new_tokens=4,
                   capture=[{"site": "pattern", "layer": 0, "head": 0}])
    native = subprocess.run([engine, "run", path, device], input=json.dumps(request) + "\n",
                            stdout=subprocess.PIPE, text=True, encoding="utf-8", check=True)
    result = json.loads(native.stdout)
    compute = result["model"]["compute"]
    if device.startswith("gpu"):
        assert compute["backend"] == "opencl" and compute["gpu_dispatches"] > 0
    assert result["token_ids"] == ids
    x = torch.tensor([ids], dtype=torch.long)
    ref = model(x, output_hidden_states=True, output_attentions=True)
    actual = torch.tensor(result["logits"])
    logits = ref.logits[0, -1]
    torch.testing.assert_close(actual, logits, atol=0.002, rtol=0.0001)
    torch.testing.assert_close(torch.tensor(result["hidden"]), ref.hidden_states[-1][0, -1],
                               atol=0.002, rtol=0.0001)
    torch.testing.assert_close(torch.tensor(result["captures"][0]["values"]),
                               ref.attentions[0][0, 0, -1], atol=1e-4, rtol=1e-4)
    assert 1 <= len(result["generated_ids"]) <= 4
    for token in result["generated_ids"]:
        assert token == logits.argmax().item()
        x = torch.cat([x, torch.tensor([[token]])], dim=1)
        logits = model(x).logits[0, -1]
    print(model.config.model_type, compute, "max logit error", (actual - ref.logits[0, -1]).abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    for directory in args.paths:
        check(args.engine.resolve(), args.device, directory)
    if not args.paths:
        dims = dict(vocab_size=61, hidden_size=32, num_hidden_layers=2, intermediate_size=48,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                    tie_word_embeddings=False, eos_token_id=None)
        for config in (
            GPT2Config(n_layer=2, n_head=4, n_embd=32, n_positions=32, vocab_size=61, eos_token_id=None),
            LlamaConfig(**dims), Qwen2Config(**dims), Qwen3Config(**dims, head_dim=8)
        ):
            with tempfile.TemporaryDirectory() as folder:
                m = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
                check(args.engine.resolve(), args.device, Path(folder), m)

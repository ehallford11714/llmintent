# TransformerLens execution in LLMIntent

Install the optional backend from the patched source tree and run a self-contained CPU check.

```bash
python -m pip install ".[transformerlens]"
python -m llmintent.lens_demo
```

The demo trains a tiny GPT-2 on a delayed copy task, saves and reloads its checkpoint, and compares the reloaded bridge with the original Hugging Face model. It ranks attention heads at the query on familiar distractors, then measures the selected head and a separate input-residual patch on 48 examples with unseen distractors. Each pair differs at the token to copy. Replacing its input residual is a positive control because it reconstructs the clean computation. The single-head experiment measures a narrower causal effect. The output reports logit margins for matched, identity and mismatched writes. This is a software check on one synthetic task.

## Load or reuse a model

```python
import torch
from llmintent.lens import Model, NodeRef, Ablate, paired_patch_experiment

backend = Model.from_pretrained("gpt2", device="cpu")
head = NodeRef(layer=0, component="attention", tensor="z", index=1, token=-1)
tokens = backend.model.to_tokens(["The capital of France is", "The capital of Italy is"])
with torch.no_grad():
    clean = backend.trace(tokens, nodes=[head])
    edited = backend.intervene(tokens, [Ablate(target=head)], nodes=[head])
    print(backend.resolve(head), clean[head].shape)
    print((edited.logits[:, -1] - clean.logits[:, -1]).norm(dim=-1))
```

A name can download a checkpoint. A local Hugging Face directory containing the model and tokenizer works offline. Loading errors propagate. **Migration from 1.18** — use `Model.array(seed=0)` for the small NumPy fixture. Earlier `Model.from_pretrained` returned that fixture even for a checkpoint name.

- `Model.from_transformerlens(bridge)` reuses an existing TransformerBridge and preserves its mode.
- `llmintent.lens_from_bundle(bundle)` instruments a runnable Hugging Face ModelBundle in place and calls eval. Keep an uninstrumented copy for independent comparisons. Reuse the returned backend for subsequent runs.
- `backend.model` exposes the native TransformerBridge, including weights, tokenization, configuration flags and architecture-specific tools. `backend.run_with_cache`, `backend.run_with_hooks`, `backend.hooks` and `backend.generate` use native signatures. Use these for gradient caches, custom filters, partial forwards and KV-cached generation.

## Select a site

`backend.available_sites()` lists names, canonical aliases, axis metadata and gating flags. Actual execution still depends on the architecture and forward path. Explicit requests fail if a hook does not run. String keys address exact registered names. Use `NodeRef(component="custom", path=name)` for edits by raw name.

| NodeRef fields | Meaning |
|---|---|
| `layer=i, tensor="pre"`, `"mid"` or `"post"` | Residual before, within or after a block |
| `layer=i, component="attention", tensor="q"`, `"k"`, `"v"` or `"z"` | Query, key, value or head result before output projection |
| `component="attention", tensor="pattern", layer=i` | Attention probabilities. Token selects the query position and index selects a head |
| `component="attention", tensor="result", layer=i` | Projected head write, where enabled via `backend.model.set_use_attn_result(True)` |
| `component="mlp", subcomponent="neuron", layer=i, index=j` | Intermediate neuron j on layers with a dense neuron axis |
| `component="mlp", layer=i` | Whole MLP output |
| `component="embed"` or `component="unembed", tensor="input"` | Embedding or input to the output projection |

Integer selectors remove those axes and retain the batch. Negative tokens count from the end. Grouped-query K and V indices select physical KV heads. DeepSeek MLA uses its declared position axis. For its z activations, structured addresses use the physical head count and value width when available. Exact raw names and the native cache keep the upstream layout. Always check layouts for model-specific hooks. Flattened sparse routers do not expose independent token selectors. Patching or ablating a pattern edits probabilities directly without renormalization.

`trace(nodes=None)` captures all available activations, which can be expensive. Pass a short list to retain only those hooks, or `nodes=[]` for logits. Selectors restrict reads and edits. The underlying cache keeps the full tensor per captured hook. `trace.cache` is the native detached ActivationCache. For example, a full cache can call `decompose_resid()`, `stack_head_results()` or `logit_attrs(...)` when supported by the architecture. Logits follow the caller's autograd mode. For detached arrays use `trace.to_trace([head], include_logits=False)` and `mechcore.storage.trace_store.TraceStore`. New snapshots persist selected arrays and JSON-compatible metadata in NPZ. Older JSON snapshots are readable.

## Compare, patch and check controls

The following toy pair uses equal-length sequences. Use independent pairs, fixed labels, no padding, and a deterministic eval-mode model in a real study. With two reversed rows, the mismatched control is identical to the recipient.

```python
corrupt = tokens.flip(0)
paris = backend.model.to_single_token(" Paris")
rome = backend.model.to_single_token(" Rome")

def scores(logits):
    difference = logits[:, -1, paris] - logits[:, -1, rome]
    return difference * difference.new_tensor([1, -1])

report = paired_patch_experiment(backend, tokens, corrupt, [head], scores, seed=42)
print(report["identity_max_abs_delta"], report["matched_minus_mismatch"])
print(report["rows"])
```

The report stores one row per example for tabular analysis, including the mismatched donor's row ID. `matched_effect` is the patched score minus the corrupt score with a percentile interval over resampled pairs. The wrong-donor comparison is descriptive because donors are shared. Review identity drift before interpreting either result. Use `pandas.DataFrame.from_records(report["rows"])` for downstream data mining. Scores alone do not establish an intention.

```python
estimates = backend.attribution_patch(corrupt, clean, [head], lambda logits: scores(logits).mean())
with torch.no_grad():
    actual = backend.patch(corrupt, clean, [head], capture=[])
    print(estimates[head].sum(), (scores(actual.logits) - scores(backend(corrupt))).mean())

    # Retain every z hook for the native all-layer sweep.
    donor = backend.trace(tokens, nodes=[f"blocks.{i}.attn.hook_z" for i in range(backend.cfg.n_layers)])
    sweep = backend.patching("get_act_patch_attn_head_out_by_pos", corrupt,
                             donor.cache, scores, reduce="none", baseline=True)
    print(sweep.effect().shape)
```

Attribution computes the signed first-order estimate, gradient times donor minus recipient activation. Sum one node's tensor for its scalar estimate. Summing along successive layers can count the same path twice. Confirm candidates by exact intervention. Matched patches require the same model and matching selected shapes. For explicit transfers between positions, construct a `Patch(target=destination, source=donor[source])` with aligned values. Same-site edits compose in caller order. Use `Steer`, `Project` and `Resample` with compatible feature widths.

For isolated paths, use `backend.patching("get_act_patch_direct_path", corrupt, donor.cache, recipient.cache, scalar_metric, src_layer=0, src_head=1, component="q")` with both caches containing the source z hook. The native sweep returns scores for inputs to later heads. Rows up to and including the source layer are placeholders. The live backend rejects a generic `EdgePatch` because a whole-site replacement would mix dependencies.

## Verification boundary

```bash
python -m pip install ".[transformerlens]" "pytest>=8"
python -m pytest -q tests/test_mechcore*.py tests/test_mechbench_mcp.py tests/test_lens*.py
```

The workflow runs those tests on CPU with Hub access disabled. GPT-2 and Llama have the deepest coverage, including backward hooks, cache decomposition, direct paths, per-example sweeps and generation. A second matrix checks raw HF logits, native cache reads, and Q/K/V/Z/pattern edits on Qwen2, Qwen3, Mistral, Gemma, Gemma2, Gemma3 text, Phi3, OLMo2, SmolLM3 and GPT-NeoX. Separate DeepSeek V3 tests cover latent attention and sparse routing. The matrix uses tiny local configurations with randomly initialized weights. Production weights, mixed precision on accelerators, distributed models, hosted CI and other architectures require separate validation. This backend delegates the underlying model implementation and analysis functions to TransformerLens. Offline synthetic graph, feature and circuit utilities remain separate.

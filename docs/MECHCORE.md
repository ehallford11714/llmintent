# MechanisticCore

MechanisticCore (`mechcore`) is the model-agnostic computational-graph layer under LLMIntent. Semantic extraction, workspace identification, intention probing, and circuit discovery should read, intervene on, and evaluate the same representation of model computation.

The graph records computational dependencies. A causal explanation of behavior still needs experimental controls.

## Live TransformerLens execution

Use the [TransformerLens guide](TRANSFORMERLENS.md) for the real-model backend, optional installation, offline demonstration, native caches and controlled interventions. The offline suite below retains its original role as a small regression check.

## Audit of duplicated LLMIntent code

Before this layer, capture, hooks, patching, and ablation were implemented separately in:

| Site | Role |
|------|------|
| `llmintent.forward.forward_hidden_states` | residual trace |
| `llmintent.anatomy.capture` | activation cache |
| `llmintent.heighten.intervention.steering_hooks` | residual steering |
| `llmintent.anatomy.ablation` / `component.ablate_ffn_units` | ablation |
| `llmintent.anatomy.cascade.no_op_hooks` | hook lifetime |
| `llmintent.retracement.transformer` | retrace hooks |
| `llmintent.jspace.workspace_model` | workspace writes |
| `llmintent.surgery` | excision and transplant |
| `llmintent.science.interchange_intervention` | interchange patch |
| `llmintent.circuits.patch_feature` | feature patch |
| `llmintent.instream` / `memslot` | capture hooks |

1.15 reuses the working LLMIntent loaders and evidence contracts. Surgery, interchange patching, and residual steering now call MechanisticCore. The remaining live-model sites stay callable and are listed as the next refactor targets.

## Seven primitives

| Primitive | Responsibility |
|-----------|----------------|
| Node | Addressable computational component |
| Edge | Dependency between components |
| State | Captured activation, weight, or internal representation |
| Trace | Record across layers, tokens, and generation steps |
| Intervention | `do(h_v = h̃_v)` on a state or dependency |
| Observable | `Y = φ(G, x)` |
| Experiment | Controlled comparison of trajectories |

The intervention effect is

\[
\Delta_{\mathcal I}(x)=\phi(G_{\mathcal I},x)-\phi(G,x).
\]

## Universal addressing

```python
from mechcore import NodeRef

node = NodeRef(layer=12, component="attention", subcomponent="head", index=4, tensor="output", token=7)
print(node.key())
```

The same address covers transformer residuals, heads, Q/K/V, MLPs, MoE experts and routers, state-space transitions, RNN gates, ViT patches, multimodal fusion, diffusion timesteps, and user-registered custom paths.

## Unified intervention engine

```python
from mechcore import ArrayModel, NodeRef, Patch

model = ArrayModel()
clean = model.trace("The capital of France is")
node = NodeRef(layer=1, component="residual", tensor="post")
dirty = model.intervene(
    "The capital of Germany is",
    [Patch(target=node, source=clean[node])],
)
print(dirty.logits)
```

| Method | Primitive |
|--------|-----------|
| Activation patching | `Patch` |
| Zero / mean ablation | `Ablate` |
| Steering | `Steer` |
| Concept erasure | `Project` |
| Causal scrubbing | `Resample` |
| Path / edge patching | `EdgePatch` |

Every experiment records baseline, negative controls, effect size, bootstrap uncertainty, and provenance.

## Read, transform, write, evaluate

Every higher-level method is a composition of four operations:

- **R** read a computational state
- **T** transform the state
- **W** write the transformed state back
- **E** evaluate the resulting computation

Logit lens reads and evaluates. Steering and patching also write. Semantic extraction can stay read-only.

## LLMIntent on top

```
LLMIntent
├── Semantic, cognitive, and behavioral interpretation
└── MechanisticCore
    ├── graphs, addressing, traces
    ├── PyTorch / Hugging Face instrumentation
    ├── unified interventions
    └── experiments with controls and provenance
```

## 1.16 expansion

The 1.16 engine adds the next instrumentation and causal layers on the same graph:

- Multiscale extraction at model, layer, block, head, feature, and operation resolution
- Architecture templates for transformer, MoE, SSM, RNN, ViT, multimodal, diffusion, and custom nodes
- Selective, compressed, lazy, and disk-backed activation cache
- Native numerical parity and unmodified-execution checks
- Matrix-free JVP, VJP, Jacobian, and Hessian-vector products
- `FeatureSpace` for PCA, SVD, ICA, SAE, dictionary, concept, DAS, transcoder, and custom bases
- Circuit discovery by ablation, ACDC-style pruning, and EAP-style edge scores, then faithfulness/completeness/sparsity validation
- Structural causal models, mediation `TE = DE + IE`, factorial interactions, and dose-response curves
- Programmable `CausalHypothesis` tests with negative controls, bootstrap intervals, and held-out reporting
- Algebra operators Observe, Decompose, Differentiate, Intervene, Trace, Attribute, Compare, Validate

These are runnable acceptance checks on planted mechanisms and the offline residual stack. They are not a claim of full TransformerLens coverage, distributed/remote execution, or independent external verification.

## PyTorch and TensorFlow hooks

The hook pipeline is:

1. **Identify** leaf modules or Keras layers.
2. **Anchor** each site with a `NodeRef` key.
3. **Hook** forward / call outputs.
4. **Capture** a trace, or **intervene** on an anchored site.
5. **Verify** that unmodified hooked execution matches the native forward.

```powershell
llmintent hooks --backend pytorch
llmintent hooks --backend tensorflow
llmintent hooks --backend all
```

TensorFlow is optional at install time (`pip install "llmintent[tensorflow]"`). If it is not installed, identification reports the backend as unavailable and does not invent Keras hooks. When TensorFlow is present, the pipeline anchors each Keras layer and checks native parity.

## 1.18 runtime

The 1.18 runtime adds:

- Graph IR from `torch.fx`, with `torch.export` and module-order fallbacks
- Architecture adapters that report unsupported operations
- Eager attention sites: Q, K, V, scores, patterns, head outputs
- A cache-aware experiment compiler and resource estimate
- TraceStore feature tables
- MechBench checks for parity, hook cleanup, IR, adapters, attention, and replay

```powershell
llmintent mechbench
python -m mechcore.mcp
```

MechBench verifies the local runtime. It is not a TransformerLens bake-off, and it does not claim distributed or multi-GPU coverage.

## CLI and MCP

```powershell
llmintent mechcore
```

MCP tools: `li_mechcore`, `li_mechbench`, `li_graph_ir`, `li_adapter`, `li_attention`, `li_compile_experiment`, `li_mcp_catalog`. Dedicated agents: `mechcore`, `mechbench`. Separate server: `python -m mechcore.mcp`.

## Limits

- The default suite runs on an offline residual stack. It does not download GPT-2.
- TransformerLens, NNsight, and JAX adapters report unavailable unless those packages are installed.
- A moved logit is an intervention effect, not a finished mechanism claim.
- Live Qwen and Glimmer forwards stay on the existing LLMIntent loaders until those paths are fully refactored onto this graph.
- Architecture templates are addressable graphs. They are not yet full live backends for every family.
- Circuit scores are hypotheses until intervention validation beats controls.
- Dose-response nonlinearity does not establish a saturation theory.

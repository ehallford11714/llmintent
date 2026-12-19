# MechanisticCore

MechanisticCore (`mechcore`) is the model-agnostic computational-graph layer under LLMIntent. Semantic extraction, workspace identification, intention probing, and circuit discovery should read, intervene on, and evaluate the same representation of model computation.

The graph records computational dependencies. A causal explanation of behavior still needs experimental controls.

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

## CLI and MCP

```powershell
llmintent mechcore
```

MCP tool: `li_mechcore`. Dedicated agent: `mechcore`.

## Limits

- The default suite runs on an offline residual stack. It does not download GPT-2.
- TransformerLens, NNsight, and JAX adapters report unavailable unless those packages are installed.
- A moved logit is an intervention effect, not a finished mechanism claim.
- Live Qwen and Glimmer forwards stay on the existing LLMIntent loaders until those paths are fully refactored onto this graph.

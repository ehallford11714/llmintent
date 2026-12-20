# LLMIntent MCP (1.5.0)

Stdio MCP so Cursor, VS Code, Claude Code, or any other agent can drive the suite without loading Qwen 27B.

Default tools stay **offline**. `li_latent` uses `backend=rule`. HF / 27B is opt-in.

## Start

```bash
python -m llmintent.mcp
python -m llmintent mcp
llmintent-mcp
python -m llmintent mcp --install
```

`--install` prints host JSON for Cursor (`.cursor/mcp.json`), VS Code, Claude Code, and a generic snippet.

This repo already ships [`.cursor/mcp.json`](../.cursor/mcp.json). Point `PYTHONPATH` at `src` if you are running from a checkout.

## Tools

| Tool | What it does |
|------|----------------|
| `li_status` | Version, atlas region ids, tool names |
| `li_install` | Host JSON snippets |
| `li_models` | Curated suite registry (offline) |
| `li_compile` | Closed region catalogue; unmatched English is dropped |
| `li_anatomy` | Anatomy: layer responsibility, complete graph (offline prior unless a model is loaded in-process), span occupancy, IV, ablation |
| `li_draft` | Prose report: template, or `slm` / `endpoint` |
| `li_isolates` / `li_motifs` | Offline isolates path |
| `li_trajectory` | Anatomy trajectory (all layers × all intents + MisAlign Flag). `isolates=true` for the motif path |
| `li_iv` | Indication vs IV (mock by default) |
| `li_latent` | ThoughtReport; default `backend=rule` |
| `li_hardware` | GPU/CPU feasibility plan |
| `li_iterate` | Hardware-aware iterative loop |
| `li_faithful` | CLT checks, CoAx backups, context restoration |
| `li_groundtruth` | Toy + Sparse Transformer + InterpBench recovery |
| `li_dictionaries` | Public/local dictionaries and dominance-aware eval |
| `li_localize` | DAS and PLOT localization |
| `li_scientist` | Experiment-running hypothesis loop |
| `li_self_repair` | CoAx and WISE set effects |
| `li_prompt_circuits` | Prompt-specific circuit families |
| `li_modeldiff` | Exclusive/shared crosscoder diffs |
| `li_steering` | Sparse mediation and GCM heads |
| `li_monitors` | Obfuscation, restoration, tax |
| `li_cot` | Sequential CoT patching |
| `li_multimodal` | VLM tracing and KV reuse |
| `li_scope` | High/medium gap suite |
| `li_agents` | List or run dedicated agents |
| `li_open_problems` | Open science register |
| `li_internal_logits` | Semantic readout of internal logits and HTML/PNG viz |
| `li_high_value` | Real-model recovery, backup repair, causal intention, public SAE eval |
| `li_combinations` | Six combination experiments with patch/ablation evidence |
| `li_autopsy` | Surgical weight prune, then isolated study of kept vs excised tissue |
| `li_shift` | Distribution impact, advanced shift studies, GAE gap, length-matched ranking, autopsy-under-shift |
| `li_surgery` | Excision, transplant, node analysis, and chunking |
| `li_excision` | Node or path excision |
| `li_transplant` | Donor-to-base transplant |
| `li_nodes` | Multi-granular node analysis |
| `li_chunking` | Residual chunking and graft |
| `li_mechcore` | Computational graph, unified interventions, and controlled experiments |
| `li_identify` | Identify and anchor PyTorch or TensorFlow hook sites |
| `li_hooks` | Hook backend status and pipeline report |
| `li_pipeline` | Identify, hook, capture, and intervene on PyTorch or TensorFlow |
| `li_mcp_catalog` | List available MCP servers and the recommended agent loop |
| `li_mechbench` | MechBench checks for IR, adapters, hooks, attention, and the compiler |
| `li_graph_ir` | Extract Mechanistic Graph IR |
| `li_adapter` | Detect an architecture adapter and report unsupported operations |
| `li_attention` | Capture eager Q/K/V, scores, patterns, and QK/OV decompositions |
| `li_compile_experiment` | Compile and execute a cache-aware intervention plan |

## Other MCP servers

| Server | Command | Role |
|--------|---------|------|
| LLMIntent | `python -m llmintent.mcp` | Interpretation, anatomy, research agents |
| MechanisticCore | `python -m mechcore.mcp` | Graph IR, adapters, attention, MechBench |
| Extractum | `python -m extractum.mcp` | Grounded project evidence |
| AutoCausal | `python -m autocausal.mcp` | Causal estimation |
| DataMine | `python -m datamine.mcp` | Feature and pattern mining |
| CausalBridge | `python -m causalbridge.mcp` | App discovery and workflows |

`llmintent mcp --install` prints host JSON for every catalogued server. A missing package stays listed as unavailable.

Resource `anatomy://atlas` and prompt `anatomy_report` are also advertised.

Typical agent loop: `li_mcp_catalog` → `li_compile` → `li_anatomy` → `li_identify` → `li_pipeline` → `li_mechbench` → `li_scientist` → `li_draft`.

## SLM / agent guide

The structured anatomy map is the source of truth. The guide only drafts prose from those facts.

**Template (offline, default)**

```bash
python -m llmintent anatomy --text "I hear a song because a dark shape is looming." --draft
python -m llmintent guide --text "I hear a song because a dark shape is looming."
```

**Live SLM in this suite**

```bash
python -m llmintent anatomy --text "..." --draft --slm gpt2
```

**OpenAI-compatible endpoint**

```bash
python -m llmintent anatomy --text "..." --draft --endpoint http://127.0.0.1:8000/v1/chat/completions
```

Env aliases: `LLMINTENT_GUIDE_URL`, `LLMINTENT_GUIDE_MODEL`, `LLMINTENT_GUIDE_KEY`.

**Your own agent (Python)**

```python
from llmintent.anatomy import map_anatomy, draft_anatomy_report

report = map_anatomy("I hear a song because a dark shape is looming.")
draft = draft_anatomy_report(
    report,
    agent=lambda system, user: my_agent.complete(system, user),
)
print(draft.markdown)
```

Resolution order: callable `agent` → `endpoint` / `LLMINTENT_GUIDE_URL` → live `slm` key → deterministic template.

Do not claim fly neuropils live inside the transformer. Residuals are correlates, not mind-reading.

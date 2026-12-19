# LLMIntent 1.11 scope

Release 1.11 builds the remaining interpretability gaps as runnable checks, dedicated agents, and MCP tools. Open literature problems stay labeled open.

## Critical

| Gap | Agent / MCP | What 1.11 runs |
|-----|-------------|----------------|
| Faithful circuit recovery | `faithful_circuits` / `li_faithful` | CLT vs per-layer check, CoAx backups, context-restoration eval |
| Ground-truth recovery | `groundtruth` / `li_groundtruth` | Hand-wired toy plus Sparse Transformer and InterpBench-style roles |
| Trained sparse dictionaries | `dictionaries` / `li_dictionaries` | Local dictionaries, optional public SAE pull, dominance-aware eval |
| Causal abstraction | `localize` / `li_localize` | DAS subspace handles and PLOT intervention signatures |
| Scientist experiments | `scientist` / `li_scientist` | Hypotheses scored from experiments the loop actually runs |

## High

| Gap | Agent / MCP | What 1.11 runs |
|-----|-------------|----------------|
| Self-repair and interactions | `self_repair` / `li_self_repair` | CoAx and WISE-style set effects |
| Prompt-specific mechanisms | `prompt_circuits` / `li_prompt_circuits` | Circuit-family clustering |
| Causal model diffing | `modeldiff` / `li_modeldiff` | Exclusive/shared partitions and a causal latent check |
| Steering as mediation | `steering` / `li_steering` | Sparse mediation masks and GCM head scores |
| Monitor evasion | `monitors` / `li_monitors` | Obfuscation, SAE-latent restoration, obfuscation tax |

## Medium

| Gap | Agent / MCP | What 1.11 runs |
|-----|-------------|----------------|
| CoT and agent trajectories | `cot` / `li_cot` | Sequential patching and scratchpad vs action |
| Multimodal and KV cache | `multimodal` / `li_multimodal` | Vision-language binding and cache-reuse inspection |

## Hardware loop

`li_hardware` and `llmintent hardware` probe CUDA, VRAM, RAM, and disk. On an RTX 5090 or other high-VRAM GPU the plan may pull a public SAE when `pull=true`. CPU or low free VRAM stays on the local testbeds.

## Open problems

These are not claimed as solved:

- When is a CLT circuit the model's circuit?
- Which faithfulness objective recovers mechanisms?
- Are SAE features atomic units?
- Do transcoder hierarchies inherit SAE fixes?
- Can agents explain circuits they did not find?

# Surgical analysis: excision, transplant, nodes, and chunks

These techniques sit beside autopsy. Autopsy prunes weights and studies the halves in isolation. Surgery intervenes on nodes, paths, and residual chunks.

## Rationales

**Excision.** Removing a node or path asks whether that unit is necessary. Zero and mean ablation can create a new solution, so excision is a necessity test, not a full mechanism proof. Path excision follows IPE: remove one computational path rather than a bundle of shared edges.

**Transplant.** Grafting a donor activation into a base run is activation patching. It asks whether that internal object is sufficient to move the output toward the donor behavior. Heimersheim and Nanda recommend starting coarse, then increasing granularity, then testing paths.

**Node analysis.** Coarse blocks can hide unnecessary neurons. Multi-granular node scoring ranks blocks, heads, and neurons separately so a retained block is not treated as uniformly causal.

**Chunking.** Neural chunking segments population trajectories into recurring concept units. A chunk is useful if grafting it changes behavior in a controlled way.

## Research bridge

| Technique | Anchor | What LLMIntent takes |
|-----------|--------|----------------------|
| Transplant | Heimersheim & Nanda, arXiv:2404.15255 | Donor-to-base activation graft |
| Excision / transplant | Locate, Steer, and Improve, arXiv:2601.14004 | Ablation and patching as do-interventions |
| Node analysis | Multi-granular node pruning, arXiv:2512.10903 | Separate scores for blocks and neurons |
| Path excision | IPE, BlackboxNLP 2025 | Isolate one path rather than shared edges |
| Chunking | Neural chunking, arXiv:2505.11576 | Segment trajectories, then graft chunks |

## CLI and MCP

```powershell
llmintent surgery
llmintent excision
llmintent transplant
llmintent nodes
llmintent chunking
```

MCP tools for agents: `li_surgery`, `li_excision`, `li_transplant`, `li_nodes`, `li_chunking`, plus `li_autopsy` and `li_shift`.

Every retained claim still needs an ablation or patch.

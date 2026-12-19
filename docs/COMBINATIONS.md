# LLMIntent 1.12 combinations

```powershell
llmintent high-value
llmintent high-value --real
llmintent combinations
llmintent combinations --real
```

| Combine | Command surface | Causal check |
|---------|-----------------|--------------|
| Workspace + CoAx + context restoration | `combinations` | Donor write, then primary ablation and backup repair |
| J-space + DAS/PLOT | `combinations` | Readable mid-layer direction, then DAS interchange and PLOT signatures |
| Ground truth + scientist + 27B | `combinations --real` | Sparse Transformer recovery, then local Qwen 27B NF4 residuals |
| Monitors + SAE restoration + tax | `combinations` | Probe evasion, latent restoration, obfuscation tax |
| Model diff + checkpoints | `combinations` | Exclusive tuned latent, then ablation of tool/refusal margin |
| Isolates + prompt circuits | `combinations` | Same-task wording split into circuit families |

`--real` loads the local `Qwen/Qwen3.8-27B` snapshot in NF4 when the 5090 has free VRAM. Glimmer forwards stay deferred. Public SAE pulls run only on a high-VRAM plan; if the Hub is unreachable the loader falls back to a local fixture and still runs dominance-aware evaluation.

Scientist reports reject a supported claim unless it carries an ablation or patch.

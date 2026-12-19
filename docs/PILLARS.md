# LLMIntent 1.11 research pillars

Release 1.10 organizes the suite around ten pillars and adds ground-truth recovery so claims can be checked against known mechanisms.

| Pillar | Module | What it adds |
|--------|--------|----------------|
| Semantic | `llmintent.science.fit_sparse_dictionary` | Learned sparse dictionaries and superposition metrics |
| Geometric | `persistent_homology_h0`, `nonlinear_transport_map` | Latent topology and nonlinear transport |
| Anatomical | `llmintent.dynamic_anatomy` | `Function = f(layer, token, context, task)` |
| Circuit | `llmintent.circuits` | Cross-layer transcoders and feature attribution graphs |
| Dynamical | `koopman_dmd`, `system_identify` | Residual trajectory dynamics |
| Causal | interchange, scrubbing, mediation, abstraction | Which mechanisms produce behavior |
| Behavioral | `agent_trajectory_stats`, `reasoning_benchmark_score` | Decisions and longer trajectories |
| Control | `llmintent.directions` expansions | Attention-guided, nonlinear, context-adaptive steering |
| Comparative | `llmintent.modeldiff` | Feature correspondence and checkpoint differencing |
| Scientific | `llmintent.groundtruth`, `llmintent.scientist` | Known-mechanism recovery and falsification |

## Ground-truth checks

`llmintent groundtruth` runs a hand-wired sparse model and asks LLMIntent to recover:

- a planted semantic direction
- a known arithmetic pathway
- a workspace read/write coordinate
- rejection of a correlated decoy
- a null result for a mechanism that was never planted

## CLI

```powershell
llmintent pillars
llmintent groundtruth
llmintent scientist
```

Sparse codes, attribution edges, and dynamic anatomy scores are experimental measurements. Causal claims require the ablation / interchange checks.

## 1.11 additions

See [`SCOPE.md`](SCOPE.md) and [`TUTORIAL_111.md`](TUTORIAL_111.md). The 1.11 loop adds faithful circuit checks, Sparse Transformer / InterpBench recovery, public dictionary loading, DAS/PLOT localization, dedicated agents, and MCP tools for every gap.

# Tutorial: LLMIntent 1.11 research loop

This tutorial runs the offline 1.11 checks, then the hardware-aware loop.

## 1. Install

```powershell
pip install llmintent==1.11.0
```

From a checkout:

```powershell
$env:PYTHONPATH = "src"
```

## 2. See what the machine can run

```powershell
llmintent hardware
```

On an RTX 5090 the plan reports `cuda_5090` and may allow public SAE pulls. On CPU it stays on local testbeds.

## 3. Run the critical checks

```powershell
llmintent groundtruth
llmintent scientist
llmintent iterate
```

`groundtruth` now recovers Sparse Transformer neurons and InterpBench-style mapper/indicator roles, not only the 16-d toy.

`scientist` runs the experiments first, then keeps only hypotheses that clear those checks.

## 4. Run one dedicated agent

```powershell
llmintent agents
llmintent agents --name faithful_circuits
llmintent agents --all
```

## 5. Drive the same agents from MCP

```powershell
llmintent mcp
```

Useful tools: `li_hardware`, `li_iterate`, `li_faithful`, `li_groundtruth`, `li_dictionaries`, `li_localize`, `li_scientist`, `li_self_repair`, `li_prompt_circuits`, `li_modeldiff`, `li_steering`, `li_monitors`, `li_cot`, `li_multimodal`, `li_open_problems`.

## 6. Optional public dictionary pull

```powershell
llmintent iterate --pull
```

The loop pulls only if the hardware plan allows it. If the download fails, it falls back to a local fixture and keeps going.

## 7. Read the open register

```python
from llmintent import open_problems
print(open_problems())
```

Do not treat a passed local check as a closed literature problem.

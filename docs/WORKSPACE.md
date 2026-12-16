# Donor-specific workspace experiments

LLMIntent 1.10.0rc1 checks whether writing a donor direction into a source prompt increases the donor token’s own logit beyond removing the source direction. It also checks the relative source–donor margin. These are local tests of a specified edit at one block output.

## Start with known outcomes

Run these commands from the source directory in an environment with Python 3.10 or newer.

```sh
python -m pip install -e .
python -m llmintent workspace demo --output-dir artifacts/demo
python -m llmintent validate --format json
```

Open `artifacts/demo/workspace.html` and expand **Donor blind**. Its joint gain is 2.5, all of which comes from source ablation. The additional gain and the donor score change both equal zero. **Signed write** and **Source suppression** have the same 2.5 incremental margin gain. Only the first increases the donor score.

The demo runs offline and returns status 1 on an unexpected outcome. The separate `validate` command runs the anatomy battery, including these fixtures, and returns status 1 if a claim fails its kill criterion. Weight-dependent anatomy checks are skipped unless a model is supplied.

## Run a model

```sh
python -m llmintent workspace run --model HuggingFaceTB/SmolLM2-135M --layers 9 19 29 --device cpu --cases examples/workspace_pairs.jsonl --output-dir artifacts/smol
python -m llmintent workspace run --model distilgpt2 --layers 1 3 5 --device cpu --cases examples/workspace_pairs.jsonl --output-dir artifacts/gpt
python -m llmintent workspace report artifacts/smol/workspace.json --output-dir artifacts/rebuilt
```

The loader accepts local checkpoints, Hugging Face identifiers and suite keys. Remote model code is disabled. The first run may download weights. Keep the checkpoint revision fixed for replication. Use a private eager causal model with addressable transformer blocks. The scorer edits block outputs via temporary forward hooks, disables the KV cache and restores each module’s training mode on exit. Concurrent calls on that model could see the changes.

- `--layers` uses zero-based block indices. Embeddings do not count as a block. `--position -1` selects the final token in each prompt. An earlier position changes the edit site while both logits still come from the final source position.
- The default readouts are raw output-head rows. At the last block these directions can act almost directly on the output. Early blocks may encode the information in a different basis. This baseline does not fit a Jacobian lens.
- `--readouts bank.npz` supplies frozen real vectors keyed by `layer_<block>_token_<id>`, e.g. `layer_19_token_7042`. Include every requested block and target, including wrong donors. Each vector must have the block’s hidden dimension and be in the same uncentered residual coordinates. Learn directions on separate data. Never use the test pairs for readout fitting or threshold selection.
- The default batch size is 16. With 99 controls and one wrong target, an identifiable edit scores 402 states in 26 forwards after two capture passes. Lower the batch size if memory is tight. For an NF4-capable installation, `--load-in-4bit` uses the existing model loader. GPU and NF4 behavior require separate checks.
- The intact source is also replayed in the first batch. If either target changes by more than 0.01 logits from capture, the run stops. Try batch size 1 and a stable precision. Inspect the unedited prompts’ target preferences and any copying warnings even when a directional test passes.
- Each completed pair is saved under `.workspace/` inside the output directory. Repeat the same command with `--resume` after an interruption. The runner checks case and direction hashes, configuration, model metadata, tokenization and both fresh captures before reusing scores. A configuration mismatch or corrupted checkpoint stops reuse. A change in the captured values triggers fresh scoring for that pair, even when caused by tiny floating-point differences. These checks do not hash the entire model. Use a fresh directory after modifying weights or software. A run without `--resume` recomputes and replaces the outputs.
- The model command returns status 0 for a completed experiment, including when every write is unconfirmed. Invalid arguments or model errors return status 2. The report command recreates CSV and HTML without model inference.

## Prepare cases

Use UTF-8 JSON Lines, one object per pair. Choose controls before evaluating the model.

```json
{"case_id":"capitals","group_id":"geography","source":"The capital of France is","donor":"The capital of Germany is","source_target":" Paris","donor_target":" Berlin","wrong_targets":[" Rome"]}
```

Every candidate must append exactly one distinct, nonspecial token in **both** contexts without changing the tokenization of the prefix. Preserve leading spaces. Prompts are encoded literally with special tokens disabled. Wrong targets should be plausible matched alternatives. Their directions are tested as substitute writes while the measured targets remain fixed.

Give related paraphrases and repeated prompts the same group ID. Reusing a tokenized prompt across groups is rejected. Grouping by related templates, donors or tasks still requires study design. The sample pairs are engineering checks with three small groups. They cannot establish a population effect.

## Read the reports

The JSON contains settings, source and donor token IDs, two baseline score pairs in source–donor order, replay errors, per-pair controls, failed checks and layer summaries. CSV contains the main metrics and HTML provides expandable diagnostics. Reports omit the prompt strings. Case names, group IDs, model names and token IDs may still be sensitive.

Let `M=S-D` be the source logit minus the donor logit. Denote the unmodified source by `h`, the source after projection removal by `a`, and the donor write by `w`.

| Metric | Contrast | Interpretation |
| --- | --- | --- |
| Ablation drop | `M(h)-M(a)` | Source loss under removal |
| Joint gain | `M(h)-M(a+w)` | Removal and writing together |
| Incremental gain | `M(a)-M(a+w)` | Additional movement toward the donor |
| Donor score change | `D(a+w)-D(a)` | Change in the donor token’s own logit |

The strict gate requires source and donor cosine contrasts of at least 0.18, a positive source baseline margin, a causal source ablation, an identifiable donor component, and both relative and absolute write effects. The default ablation margin is 0.05 logits. The default write margin is 0.10 logits. These are operational defaults and need independent calibration for new tasks.

Random writes preserve both the donor write norm and its source-axis component. The independent component is randomized in the orthogonal complement, reversed, or replaced by a wrong-donor direction. Matched ablations use the actual removal magnitude. The legacy joint comparison is retained as an additional check.

To get the reference rank, count control effects at least as large as the observed effect minus the practical margin. Add one to the count and divide by the number of controls plus one. Ties count against the candidate. The gate requires a rank at or below alpha and a bootstrap lower bound for excess over the control mean above the practical margin. With alpha 0.05 the minimum is 19 controls. The runner rejects insufficient budgets. Ranks have a randomization-test interpretation only under exchangeability.

The control intervals describe random directions for a fixed pair. Group intervals resample independent prompt groups with equal weights, separately for each block. One group yields no cohort interval. Very few groups and constant outcomes can give misleadingly narrow intervals. A layer search is exploratory. Use a held-out confirmatory block or correct for multiple testing before making stronger claims. Confirmation alone cannot establish natural mediation, global broadcasting or consciousness.

## Python API

```python
from llmintent import WorkspaceConfig, load_workspace_cases, run_workspace_study
from llmintent.models import load_model_bundle
from llmintent.workspace_cli import save_workspace_run

bundle = load_model_bundle("distilgpt2", device="cpu", causal=True, trust_remote_code=False)
run = run_workspace_study(
    bundle, load_workspace_cases("examples/workspace_pairs.jsonl"), [1, 3, 5],
    config=WorkspaceConfig(batch_size=16), checkpoint_dir="artifacts/python/.workspace",
)
save_workspace_run(run, "artifacts/python")
```

For custom models use `workspace_model_pair` and `evaluate_workspace_batch`. The scorer maps a NumPy matrix of shape `[batch, hidden]` to scores of shape `[batch, 2]`, with the source in column zero. The lower-level scalar `evaluate_workspace_tiers` keeps the legacy margin callback. Its default random control count has increased from 5 to 99. A relative-only positive can still set `workspace_functional` for compatibility. Use `workspace_donor_confirmed` for strict comparisons and supply `donor_score_fn`, `require_donor_score=True` and wrong directions in scalar studies. Both new high-level runners use strict scoring.

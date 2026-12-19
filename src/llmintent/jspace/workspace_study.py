"""Run preselected residual interventions across pairs and blocks.

The default directions are raw output-head rows, a diagnostic baseline. Supply
independently fitted directions for layer-specific tests. Prompt text stays out
of the report. Each block gets a separate, group-weighted descriptive summary.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np

from llmintent.jspace.workspace_eval import (
    WorkspaceTierReport,
    evaluate_workspace_batch,
    summarize_workspace_cohort,
)
from llmintent.jspace.workspace_files import PairStore
from llmintent.jspace.workspace_model import workspace_model_pair
from llmintent.models import ModelBundle, get_transformer_layers, get_unembedding_matrix


@dataclass(frozen=True)
class WorkspaceConfig:
    """Thresholds are in raw logit units except for the cosine contrast floor."""

    seed: int = 0
    n_random_controls: int = 99
    n_bootstrap: int = 1000
    alpha: float = 0.05
    batch_size: int = 16
    avail_floor: float = 0.18
    ablation_margin: float = 0.05
    swap_margin: float = 0.10
    position: int = -1

    def __post_init__(self):
        for name in ("seed", "n_random_controls", "n_bootstrap", "batch_size", "position"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.seed < 0 or self.batch_size < 1 or self.n_random_controls < 1:
            raise ValueError("seed must be nonnegative and batch size and controls must be positive")
        if self.n_bootstrap < 200:
            raise ValueError("n_bootstrap must be at least 200")
        if not 0 < self.alpha < 1 or 1 / (self.n_random_controls + 1) > self.alpha:
            raise ValueError("choose 0 < alpha < 1 and enough controls for 1/(controls+1) <= alpha")
        if not 0 <= self.avail_floor <= 2:
            raise ValueError("avail_floor must be between zero and two")
        for value in (self.ablation_margin, self.swap_margin):
            if not np.isfinite(value) or value < 0:
                raise ValueError("effect margins must be finite and nonnegative")

    def gate(self) -> dict:
        args = asdict(self)
        del args["position"]
        return args


@dataclass(frozen=True)
class WorkspaceCase:
    """One prompt pair with exact one-token continuations, including leading spaces."""

    case_id: str
    group_id: str
    source: str
    donor: str
    source_target: str
    donor_target: str
    wrong_targets: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.wrong_targets, (list, tuple)) or not self.wrong_targets:
            raise ValueError("supply at least one wrong target in wrong_targets")
        object.__setattr__(self, "wrong_targets", tuple(self.wrong_targets))
        fields = (self.case_id, self.group_id, self.source, self.donor,
                  self.source_target, self.donor_target, *self.wrong_targets)
        if any(not isinstance(s, str) or not s.strip() for s in fields):
            raise ValueError("all case fields must contain nonblank text")
        if self.source == self.donor:
            raise ValueError("source and donor prompts must differ")


def load_workspace_cases(path: str | Path) -> list[WorkspaceCase]:
    """Read UTF-8 JSON Lines, rejecting unknown or missing fields."""
    cases = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    cases.append(WorkspaceCase(**json.loads(line)))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"case line {number}: {exc}") from exc
    _check_cases(cases)
    return cases


def _check_cases(cases):
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("provide at least one case and unique case_id values")


def _encode(case, tokenizer, position):
    targets = (case.source_target, case.donor_target, *case.wrong_targets)
    prompts, token_ids = [], []
    for prompt in (case.source, case.donor):
        ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        if not -len(ids) <= position < len(ids):
            raise ValueError(f"{case.case_id}: invalid position for prompt length {len(ids)}")
        prompts.append(ids)
        target_ids = []
        for target in targets:
            full = list(tokenizer.encode(prompt + target, add_special_tokens=False))
            if len(full) != len(ids) + 1 or full[:-1] != ids:
                raise ValueError(f"{case.case_id}: {target!r} must append one token without re-tokenizing the prompt")
            target_ids.append(int(full[-1]))
        token_ids.append(target_ids)
    if prompts[0] == prompts[1]:
        raise ValueError(f"{case.case_id}: prompts tokenize identically")
    if token_ids[0] != token_ids[1] or len(set(token_ids[0])) != len(targets):
        raise ValueError(f"{case.case_id}: need distinct target IDs, identical across contexts")
    if set(token_ids[0]).intersection(getattr(tokenizer, "all_special_ids", ())):
        raise ValueError(f"{case.case_id}: special tokens cannot serve as targets")
    return prompts, token_ids[0]


def _summarize(run, config):
    for layer in dict.fromkeys(row["layer"] for row in run["results"]):
        rows = [row for row in run["results"] if row["layer"] == layer]
        groups = [row["group_id"] for row in rows]
        reports = [WorkspaceTierReport(**row["report"]) for row in rows]
        cohort = None
        if run["kind"] == "model" and len(set(groups)) >= 2:
            cohort = summarize_workspace_cohort(
                reports, group_ids=groups, seed=config.seed,
                alpha=config.alpha, n_bootstrap=config.n_bootstrap,
            )
        run["layers"].append({
            "layer": layer, "n_pairs": len(rows), "n_groups": len(set(groups)),
            "confirmed": sum(r.workspace_donor_confirmed for r in reports), "cohort": cohort,
        })
    return run


def _new_run(kind, model, readout, config):
    from llmintent import __version__

    return {
        "schema_version": 1, "llmintent_version": __version__, "kind": kind,
        "model": model, "config": asdict(config), "readout": readout, "layers": [], "results": [],
    }


def _score_case(config, case_id, group_id, layer, hs, hd, directions, scorer):
    batches = states = 0
    baseline = None

    def counted(x):
        nonlocal batches, states, baseline
        scores = scorer(x)
        if batches == 0:
            # The batched intervention stream starts with the intact source.
            baseline = scores[0].copy()
        batches += 1
        states += len(x)
        return scores

    report = evaluate_workspace_batch(
        hs, hd, directions[0], directions[1], counted,
        negative_donor_readouts=directions[2:], **config.gate(),
    )
    return {
        "case_id": case_id, "group_id": group_id, "layer": layer,
        "report": report.to_dict(), "batches": batches, "states": states, "warnings": [],
    }, baseline


def workspace_demo(config: WorkspaceConfig = WorkspaceConfig()) -> dict:
    """Exercise six synthetic mechanisms with known strict donor outcomes."""
    run = _new_run("synthetic", "Synthetic controls", "Orthogonal unit vectors", config)
    e = np.eye(16)
    tests = [
        ("Signed write", True, lambda x, y, z: (x, y)),
        ("Donor blind", False, lambda x, y, z: (x, 0 * y)),
        ("Source suppression", False, lambda x, y, z: (x - y, 0 * y)),
        ("Sign insensitive", False, lambda x, y, z: (x, abs(y))),
        ("Wrong donor equivalent", False, lambda x, y, z: (x, y + z)),
        ("Available only", False, lambda x, y, z: (x * 0 + 1, y * 0)),
    ]
    for name, expected, scores in tests:
        def score(x, fn=scores):
            return np.column_stack(fn(*x[:, :3].T))

        row, _ = _score_case(config, name, name, 0, 2.5 * e[0], 2.5 * e[1], e[:3], score)
        row["expected"] = expected
        run["results"].append(row)
    return _summarize(run, config)


def _model_directions(model, tokens, layers, readouts):
    """Materialize only requested output rows, even for a large vocabulary."""
    if readouts is None:
        weight = get_unembedding_matrix(model)
        if min(tokens) < 0 or max(tokens) >= weight.shape[0]:
            raise ValueError("target token outside output-head vocabulary")
        selected = weight[tokens].detach().float().cpu().numpy()
        return {(layer, token): row for layer in layers for token, row in zip(tokens, selected)}
    directions = {}
    for layer in layers:
        for token in tokens:
            key = f"layer_{layer}_token_{token}"
            if key not in readouts:
                raise ValueError(f"missing readout {key}")
            v = np.asarray(readouts[key])
            if (v.ndim != 1 or v.dtype.kind not in "fiu" or not np.isfinite(v).all()
                    or np.linalg.norm(v) <= 1e-12):
                raise ValueError(f"{key} must be a finite nonzero vector")
            directions[layer, token] = v
    return directions


def _measure_pair(config, case, layer, pair, prompts, ids, vectors):
    row, baseline = _score_case(
        config, case.case_id, case.group_id, layer, pair.h_source, pair.h_donor,
        [vectors[layer, token] for token in ids], pair.score_batch,
    )
    row.update(
        target_ids=ids, source_logits=pair.source_logits.tolist(),
        donor_logits=pair.donor_logits.tolist(),
        replay_max_error=float(np.max(np.abs(pair.source_logits - baseline))),
        edited_token_ids=[prompt[config.position] for prompt in prompts],
    )
    if pair.donor_logits[1] <= pair.donor_logits[0]:
        row["warnings"].append("The unedited donor prompt did not favor the donor target.")
    if pair.source_logits[0] <= pair.source_logits[1]:
        row["warnings"].append("The unedited source prompt did not favor the source target.")
    if any(token in prompt for token in ids[:2] for prompt in prompts):
        row["warnings"].append("A target token occurs in a prompt. Check for token copying.")
    if row["replay_max_error"] > 0.01:
        raise ValueError(f"{case.case_id}: intact replay drift exceeds 0.01 logits. Check precision or reduce batch size.")
    return row


def run_workspace_study(
    bundle: ModelBundle, cases: Sequence[WorkspaceCase], layers: Sequence[int], *,
    config: WorkspaceConfig = WorkspaceConfig(),
    readouts: Mapping[str, np.ndarray] | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    on_result: Callable[[dict], None] | None = None,
) -> dict:
    """Validate an entire paired design before scoring, then sweep block outputs.

    Use a private, eager causal model. Each case requires at least one wrong
    target. Optional readouts use keys layer_{block}_token_{id}. The default
    output-head directions can be weak proxies for early residual streams.
    Layer summaries are descriptive. Repeated cases must share a group ID.
    Checkpointing saves only completed pairs. Resume repeats both unmodified
    captures and checks their digest, the inputs and settings before reuse.
    """
    if resume and checkpoint_dir is None:
        raise ValueError("resume needs a checkpoint_dir")
    if not bundle.is_causal:
        raise ValueError("workspace experiments require a causal language model")
    cases, layers = list(cases), list(layers)
    _check_cases(cases)
    n_layers = len(get_transformer_layers(bundle.model))
    if (not layers or any(type(i) is not int or not 0 <= i < n_layers for i in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError(f"provide unique zero-based block indices in [0, {n_layers})")
    encoded = [_encode(case, bundle.tokenizer, config.position) for case in cases]
    prompt_groups = {}
    for case, (prompts, _) in zip(cases, encoded):
        for prompt in prompts:
            if prompt_groups.setdefault(tuple(prompt), case.group_id) != case.group_id:
                raise ValueError("reused prompts must share one group_id")
    tokens = sorted({tok for _, target_ids in encoded for tok in target_ids})
    vectors = _model_directions(bundle.model, tokens, layers, readouts)
    readout_name = "Raw output-head rows" if readouts is None else "Supplied per-block directions"
    run = _new_run("model", bundle.name, readout_name, config)
    run["cases_sha256"] = sha256(json.dumps([asdict(c) for c in cases], sort_keys=True).encode()).hexdigest()
    run["revision"] = getattr(getattr(bundle.model, "config", None), "_commit_hash", None)
    run["device"] = str(bundle.device)
    readout_hash = sha256()
    for key, value in vectors.items():
        readout_hash.update(str(key).encode())
        readout_hash.update(np.asarray(value, dtype="<f8").tobytes())
    run["readouts_sha256"] = readout_hash.hexdigest()
    store = (PairStore(checkpoint_dir, run, layers, encoded, resume)
             if checkpoint_dir is not None else None)
    for layer in layers:
        for case, (prompts, ids) in zip(cases, encoded):
            with workspace_model_pair(
                bundle.model, *prompts, layer=layer, position=config.position,
                source_target=ids[0], donor_target=ids[1],
            ) as pair:
                compute = partial(_measure_pair, config, case, layer, pair, prompts, ids, vectors)
                row = store.evaluate(case.case_id, layer, pair, compute) if store else compute()
            run["results"].append(row)
            if on_result is not None:
                on_result(row)
    return _summarize(run, config)

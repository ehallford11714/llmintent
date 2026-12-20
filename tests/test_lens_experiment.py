"""Checks for paired effects and donor controls with known exact scores."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from llmintent.lens_experiment import paired_patch_experiment
from mechcore import NodeRef

CLEAN = torch.tensor([[1, 3], [2, 4], [3, 7], [4, 10]])
CORRUPT = torch.tensor([[1, 1], [2, 2], [3, 3], [4, 4]])
NODES = [NodeRef(layer=0, token=i) for i in range(2)]


class SumBackend:
    model_id = "sum"

    def trace(self, tokens, *, nodes):
        assert not torch.is_grad_enabled()
        values = tokens.float()
        logits = values.cumsum(1).unsqueeze(-1)
        return SimpleNamespace(logits=logits, states={n: values[:, n.token] for n in nodes})

    def patch(self, tokens, source, nodes, *, capture):
        assert tuple(nodes) == tuple(NODES)
        assert capture == []
        result = tokens.clone()
        for n in nodes:
            result[:, n.token] = source.states[n]
        return self.trace(result, nodes=[])


def margin(logits):
    return logits[:, -1, 0] * torch.arange(1, 5)


def test_joint_patch_and_controls():
    def run():
        return paired_patch_experiment(
            SumBackend(), CLEAN, CORRUPT, NODES, margin, seed=8, n_boot=64
        )

    report = run()
    assert json.loads(json.dumps(report, allow_nan=False)) == run()
    assert report["model_id"] == "sum"
    assert report["nodes"] == [n.to_dict() for n in NODES]
    assert report["identity_max_abs_delta"] == 0.0
    rows = report["rows"]
    assert sorted(row["mismatch_donor"] for row in rows) == list(range(4))
    for i, row in enumerate(rows):
        j = row["mismatch_donor"]
        assert i != j
        assert row["matched"] == row["clean"] == CLEAN[i].sum().item() * (i + 1)
        assert row["identity"] == row["corrupt"] == CORRUPT[i].sum().item() * (i + 1)
        assert row["mismatch"] == CLEAN[j].sum().item() * (i + 1)
    effect = report["matched_effect"]
    deltas = np.array([2, 4, 12, 24])
    assert effect["mean"] == deltas.mean()
    draws = np.random.default_rng(8).choice(deltas, (64, 4)).mean(axis=1)
    np.testing.assert_allclose(
        [effect["ci_low"], effect["ci_high"]], np.quantile(draws, [0.025, 0.975])
    )
    assert report["matched_minus_mismatch"] > 0


@pytest.mark.parametrize(
    "score",
    [
        lambda x: x.sum(),
        lambda x: x[:, -1],
        lambda x: x[:, -1, 0] * float("nan"),
        lambda x: [1] * len(x),
    ],
)
def test_rejects_invalid_scores(score):
    with pytest.raises(ValueError, match="score"):
        paired_patch_experiment(SumBackend(), CLEAN, CORRUPT, NODES, score)


@pytest.mark.parametrize(
    "clean,corrupt,nodes",
    [
        (CLEAN, CORRUPT[:-1], NODES),
        (CLEAN[:1], CORRUPT[:1], NODES),
        (CLEAN[:, 0], CORRUPT[:, 0], NODES),
        (CLEAN, CORRUPT, []),
        (CLEAN, CORRUPT, NODES * 2),
    ],
)
def test_rejects_invalid_inputs(clean, corrupt, nodes):
    with pytest.raises(ValueError):
        paired_patch_experiment(SumBackend(), clean, corrupt, nodes, margin)


def test_rejects_malformed_logits_and_training_mode():
    backend = SumBackend()
    backend.trace = lambda *a, **kw: SimpleNamespace(logits=torch.ones(4, 1, 2))
    with pytest.raises(ValueError, match="logits"):
        paired_patch_experiment(backend, CLEAN, CORRUPT, NODES, margin)
    backend.model = torch.nn.Dropout()
    with pytest.raises(ValueError, match="eval"):
        paired_patch_experiment(backend, CLEAN, CORRUPT, NODES, margin)

"""Offline, exact and randomly initialized model tests for residual replacement."""

import numpy as np
import pytest
import torch
from torch import nn

from llmintent.jspace.workspace_eval import evaluate_workspace_batch
from llmintent.jspace.workspace_model import workspace_model_pair


class _Double(nn.Module):
    def __init__(self, as_tuple):
        super().__init__()
        self.as_tuple = as_tuple

    def forward(self, x):
        return (2 * x, "preserved") if self.as_tuple else 2 * x


class _Prefix(nn.Module):
    def forward(self, x):
        return x.cumsum(dim=1)


class _LM(nn.Module):
    """Each next-token logit is twice that token's count in the prefix."""

    def __init__(self, as_tuple=False, width=4):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(torch.eye(width))
        self.layers = nn.ModuleList([_Double(as_tuple), _Prefix()])
        self.batches = []
        self.problem = None

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, *, use_cache, logits_to_keep=0):
        assert use_cache is False and logits_to_keep == 1
        assert not self.training and not torch.is_grad_enabled()
        self.batches.append(len(input_ids))
        x = self.embedding(input_ids)
        if self.problem != "skip":
            x = self.layers[0](x)
            if isinstance(x, tuple):
                x, extra = x
                assert extra == "preserved"
        if self.problem == "twice":
            x = self.layers[0](x)
        if self.problem == "exception":
            raise RuntimeError("deliberate model failure")
        if self.problem == "nan":
            x = x * torch.nan
        return {"logits": self.layers[1](x)[:, -logits_to_keep:]}


def _pair(model, **kwargs):
    params = {
        "source_ids": [3, 0, 1, 2],
        "donor_ids": [[0, 2, 3]],
        "layer": 0,
        "position": -2,
        "source_target": 1,
        "donor_target": 2,
    }
    return workspace_model_pair(model, **(params | kwargs))


@pytest.mark.parametrize("as_tuple", [True, False])
def test_batch_replaces_one_site_keeps_prompt_and_scores_both_targets(as_tuple):
    model = _LM(as_tuple)
    model.layers[1].eval()
    ids = torch.tensor([3, 0, 1, 2])
    with _pair(model, source_ids=ids) as pair:
        ids.fill_(1)
        assert pair.forward_calls == 0
        np.testing.assert_equal(pair.h_source, [0, 2, 0, 0])
        np.testing.assert_equal(pair.h_donor, [0, 0, 2, 0])
        np.testing.assert_equal(pair.source_logits, [2, 2])
        np.testing.assert_equal(pair.donor_logits, [0, 2])
        states = np.stack([pair.h_source, pair.h_donor, np.zeros(4)])
        scores = pair.score_batch(states)
        np.testing.assert_equal(scores, [[2, 2], [0, 4], [0, 2]])
        assert model.batches == [1, 1, 3]
        assert pair.forward_calls == 1
        np.testing.assert_equal(
            scores, np.vstack([pair.score_batch(x[None]) for x in states])
        )
        assert pair.forward_calls == 4
        assert not model.layers[0]._forward_hooks
    assert model.training and not model.layers[1].training
    with pytest.raises(RuntimeError, match="active"):
        pair.score_batch(states)


def test_earlier_edit_after_final_mixing_has_no_effect():
    with _pair(_LM(), layer=1, position=0) as pair:
        scores = pair.score_batch(np.stack([pair.h_donor, np.ones(4)]))
        np.testing.assert_equal(scores, [[2, 2], [2, 2]])


def test_signed_write_through_model_and_strict_batch_gate():
    with _pair(_LM(width=16), source_ids=[3, 1, 0]) as pair:
        source, donor, wrong = np.eye(16)[1:4]
        report = evaluate_workspace_batch(
            pair.h_source,
            pair.h_donor,
            source,
            donor,
            pair.score_batch,
            negative_donor_readouts=[wrong],
            batch_size=16,
        )
        assert report.workspace_donor_confirmed
        assert report.donor_score_increment == report.donor_incremental_gain == 2
        assert pair.forward_calls == 26


@pytest.mark.parametrize("stage", ["capture", "score"])
@pytest.mark.parametrize(
    "problem, message",
    [
        ("exception", "deliberate"),
        ("skip", "did not run"),
        ("twice", "more than once"),
        ("nan", "nonfinite"),
    ],
)
def test_hook_cleanup_on_failure(stage, problem, message):
    model = _LM()
    existing = model.layers[0].register_forward_hook(lambda *_: None)
    if stage == "capture":
        model.problem = problem
    with pytest.raises((RuntimeError, ValueError), match=message), _pair(model) as pair:
        model.problem = problem
        pair.score_batch(pair.h_donor[None])
    assert model.training
    assert list(model.layers[0]._forward_hooks) == [existing.id]
    existing.remove()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layer": -1},
        {"layer": 2},
        {"position": -4},
        {"position": 3},
        {"source_target": 2},
        {"source_target": -1},
        {"donor_target": 4},
        {"donor_target": 2.1},
        {"source_ids": []},
        {"source_ids": [[1], [2]]},
        {"source_ids": [1.1, 2]},
        {"donor_ids": [-1]},
        {"donor_ids": [4]},
    ],
)
def test_invalid_pair_arguments(kwargs):
    model = _LM().eval()
    with pytest.raises(ValueError), _pair(model, **kwargs):
        pytest.fail("invalid pair accepted")
    assert not model.training and not model.layers[0]._forward_hooks


def test_invalid_state_batches_and_precision_overflow():
    model = _LM().half()
    with _pair(model) as pair:
        for states in (
            np.zeros((0, 4)),
            np.zeros((2, 3)),
            np.ones(4),
            np.full((2, 4), np.nan),
            np.full((1, 4), 1e8),
        ):
            with pytest.raises(ValueError, match="states"):
                pair.score_batch(states)
        assert pair.forward_calls == 0
        assert not model.layers[0]._forward_hooks


def test_random_gpt2_replay_and_batch_equivalence():
    transformers = pytest.importorskip("transformers")
    config = transformers.GPT2Config(
        vocab_size=8,
        n_embd=8,
        n_layer=2,
        n_head=2,
        n_positions=8,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        model = transformers.GPT2LMHeadModel(config)
    with _pair(model, position=-1) as pair:
        states = np.stack([pair.h_source, pair.h_donor])
        scores = pair.score_batch(states)
        np.testing.assert_allclose(scores[0], pair.source_logits, atol=1e-6)
        assert not np.allclose(scores[0], scores[1])
        scalar = np.vstack([pair.score_batch(x[None]) for x in states])
        np.testing.assert_allclose(scores, scalar, atol=1e-6)
    assert model.training
    assert not model.transformer.h[0]._forward_hooks

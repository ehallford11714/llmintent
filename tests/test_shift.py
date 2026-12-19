"""Distribution impact analysis and shift studies."""

from __future__ import annotations

import numpy as np

from llmintent.mcp import MCP_TOOLS, dispatch
from llmintent.shift import (
    care_decomposition,
    covariate_concept_shift,
    distribution_impact,
    faithfulness_gap,
    gae_realign,
    length_matched_auroc,
    ranking_direction,
    run_shift_suite,
    sae_feature_recruitment,
    shift_anchors,
    sparsity_difficulty_curve,
)


def test_shift_suite_passes():
    report = run_shift_suite()
    assert report["passed"]
    assert report["schema"] == "llmintent.shift/v2"
    assert report["impact"]["mean_kl"] > 0
    assert report["rotation"]["mean_principal_angle"] > 0
    assert report["gae_realign"]["gap_after"] < report["gae_realign"]["gap_before"]
    assert report["sparsity_curve"]["harder_is_sparser"]
    assert report["length_matched"]["matched_auroc"] < report["length_matched"]["raw_auroc"]
    assert report["backward_ranking"]["backward"]
    assert report["autopsy_under_shift"]["causal_shift"]["kept_ood"] < 0.6


def test_identical_distributions_have_zero_impact():
    p = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]
    impact = distribution_impact(p, p)
    assert impact["mean_kl"] < 1e-9
    assert impact["top1_flip_rate"] == 0.0


def test_shift_anchors_and_mcp():
    ids = {row["id"] for row in shift_anchors()}
    assert {"gae", "sparsity_ood", "two_pathway", "eigentrack", "care", "sae_ood"} <= ids
    names = {t["name"] for t in MCP_TOOLS}
    assert "li_shift" in names
    dispatched = dispatch("li_shift")
    assert dispatched["passed"]
    assert dispatched["schema"] == "llmintent.shift/v2"


def test_gae_realign_closes_faithfulness_gap():
    rng = np.random.default_rng(1)
    H_id = rng.normal(size=(32, 6))
    H_id[:, :2] += 2.0
    H_ood = rng.normal(size=(32, 6))
    H_ood[:, 2:4] += 2.0
    W = np.zeros((6, 4))
    W[:2, :2] = np.eye(2)
    gap = faithfulness_gap(H_id, H_ood, W, r=2)
    aligned = gae_realign(W, H_ood, r=2)
    assert gap["faithfulness_gap"] > 0.3
    assert aligned["gap_after"] < 1e-8


def test_sparsity_curve_and_care_and_recruitment():
    rng = np.random.default_rng(2)
    easy = rng.normal(size=(24, 10))
    hard = np.zeros((24, 10))
    hard[:, 0] = rng.normal(2.0, 0.1, size=24)
    curve = sparsity_difficulty_curve([easy, hard])
    assert curve["harder_is_sparser"]
    care = care_decomposition([np.array([1.0, 0.1]), np.array([1.0, -0.1])])
    assert care["transfers_as_shared"]
    codes_id = np.eye(6)[:4]
    codes_ood = np.eye(6)
    rec = sae_feature_recruitment(codes_id, codes_ood)
    assert rec["recruitment_ratio"] > 1.0


def test_concept_shift_and_backward_ranking():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    concept = covariate_concept_shift(X, y, X, 1 - y)
    assert concept["shift_kind"] == "concept"
    ranking = ranking_direction(np.array([0.2, 0.3, 0.4]), np.array([0.05, 0.1, 0.15]))
    assert ranking["backward"]
    matched = length_matched_auroc(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.1, 2.1, 3.1, 4.1]),
        np.array([10.0, 20.0, 30.0, 40.0]),
        np.array([10.0, 20.0, 30.0, 40.0]),
        n_bins=2,
    )
    assert matched["n_bins_used"] >= 1

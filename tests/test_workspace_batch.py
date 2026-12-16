"""Batched workspace interventions share the scalar controls and decision rule."""

import numpy as np
import pytest

from llmintent.jspace.workspace_eval import (
    evaluate_workspace_batch,
    evaluate_workspace_tiers,
)


def test_paired_scores_use_one_call_per_chunk_and_preserve_inputs():
    rs, rd, wrong = np.eye(16)[:3]
    hs, hd = 2.5 * rs, 2.5 * rd
    sizes = []

    def paired(states):
        assert states.shape[1] == 16
        assert states.dtype == np.float64 and np.isfinite(states).all()
        sizes.append(len(states))
        result = states[:, :2].copy()
        states[:] = -1  # Model-side preprocessing must not change the original vectors.
        return result

    report = evaluate_workspace_batch(
        hs, hd, rs, rd, paired, negative_donor_readouts=[wrong]
    )
    assert sizes == [16] * 25 + [2]  # 402 rows. Both targets come from the same call.
    assert report.require_donor_score and report.workspace_donor_confirmed
    assert report.donor_score_increment == report.donor_incremental_gain == 2.5
    np.testing.assert_array_equal(hs, 2.5 * rs)
    np.testing.assert_array_equal(hd, 2.5 * rd)


@pytest.mark.parametrize("batch_size", [1, 7, 32, 512])
def test_scalar_and_batched_reports_match_exactly(batch_size):
    rs, e1, e2, e3 = np.eye(16)[:4]
    rd = 0.6 * rs + 0.8 * e1
    args = (2.5 * rs + e2, 2.5 * rd, rs, rd)
    options = {
        "n_random_controls": 39,
        "n_bootstrap": 300,
        "seed": 238,
        "alpha": 0.1,
        "negative_donor_readouts": [e3, 3 * e2 + rs],
        "avail_floor": 0.08,
        "ablation_margin": 0.02,
        "swap_margin": 0.07,
        "donor_score_margin": 0.2,
        "require_donor_score": True,
    }

    def source(h):
        return h[..., 0] + 0.1 * h[..., 2] ** 2

    def donor(h):
        return 1.5 * h[..., 1] - 0.4 * h[..., 3]

    scalar = evaluate_workspace_tiers(
        *args,
        lambda h: source(h) - donor(h),
        donor_score_fn=donor,
        **options,
    )
    batched = evaluate_workspace_batch(
        *args,
        lambda h: np.column_stack((source(h), donor(h))),
        batch_size=batch_size,
        **options,
    )
    # Compare unrounded measurements, intervals, ranks and notes.
    assert scalar == batched


@pytest.mark.parametrize("source_suppression", [False, True])
def test_no_target_gain_cannot_confirm_a_donor_write(source_suppression):
    rs, rd = np.eye(16)[:2]

    def paired(h):
        source = h[:, 0] - h[:, 1] if source_suppression else h[:, 0]
        return np.column_stack((source, np.zeros_like(source)))

    report = evaluate_workspace_batch(
        2.5 * rs, 2.5 * rd, rs, rd, paired, require_donor_score=False
    )
    assert report.relative_write_supported == source_suppression
    assert report.donor_score_increment == 0
    assert "absolute_donor_score" in report.failed_checks
    assert not report.workspace_functional


@pytest.mark.parametrize("dim", [1, 8])
def test_collinear_donor_skips_unidentifiable_controls(dim):
    r = np.eye(dim)[0]
    sizes = []

    def paired(states):
        sizes.append(len(states))
        return np.column_stack((states[:, 0], -states[:, 0]))

    report = evaluate_workspace_batch(
        r,
        -r,
        r,
        -r,
        paired,
        batch_size=13,
        n_random_controls=19,
        n_bootstrap=200,
    )
    assert sizes == [13] * 4 + [10]
    assert report.matched_donor_controls is report.donor_score_controls is None
    assert "independent_donor_component" in report.failed_checks
    assert not report.workspace_donor_confirmed


@pytest.mark.parametrize("batch_size", [0, -1, 2.5, True, np.bool_(False)])
def test_invalid_batch_size_rejected_before_scoring(batch_size):
    rs, rd = np.eye(2)
    with pytest.raises(ValueError, match="batch_size"):
        evaluate_workspace_batch(rs, rd, rs, rd, pytest.fail, batch_size=batch_size)


@pytest.mark.parametrize(
    "bad_scores",
    [
        lambda h: h[:, 0],
        lambda h: h[:-1, :2],
        lambda h: h[:, :3],
        lambda h: h[:, :2].astype(complex),
        lambda h: np.full((len(h), 2), np.nan),
        lambda h: np.full((len(h), 2), np.inf),
        lambda h: np.tile([1e308, -1e308], (len(h), 1)),
    ],
)
def test_bad_batch_scores_fail_closed(bad_scores):
    rs, rd = np.eye(4)[:2]
    with pytest.raises(ValueError, match="score_batch"):
        evaluate_workspace_batch(rs, rd, rs, rd, bad_scores)

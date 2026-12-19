"""Regression and adversarial unit tests for donor-specific workspace validation."""
import json
import unittest

import numpy as np

from llmintent.jspace.workspace_eval import (
    WorkspaceTierReport,
    evaluate_workspace_tiers,
    summarize_workspace_cohort,
)


class WorkspaceDonorValidationTests(unittest.TestCase):
    def setUp(self):
        self.e = np.eye(16)
        self.rs, self.rd = self.e[:2]
        self.hs, self.hd = 2.5 * self.rs, 2.5 * self.rd

    def evaluate(self, margin, **kwargs):
        return evaluate_workspace_tiers(self.hs, self.hd, self.rs, self.rd, margin, **kwargs)

    def test_release_counterexample_seed_zero(self):
        r = self.evaluate(lambda h: float(h[0]), seed=0)
        self.assertTrue(r.available)
        self.assertTrue(r.causally_relevant)
        self.assertEqual(r.ablation_drop, 2.5)
        self.assertEqual(r.write_swap_gain, 2.5)
        self.assertEqual(r.donor_incremental_gain, 0.0)
        self.assertFalse(r.workspace_functional)
        self.assertEqual(r.verdict, "causal_not_writable")
        self.assertIn("increment_over_ablation", r.failed_checks)
        self.assertEqual(r.evidence_scope, "relative_margin_only")

    def test_donor_blind_across_seeds(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                r = self.evaluate(lambda h: h[0], seed=seed)
                self.assertFalse(r.workspace_functional)
                self.assertEqual(r.donor_incremental_gain, 0)

    def test_true_signed_write_passes_and_preserves_legacy_positive(self):
        r = self.evaluate(lambda h: float(h[0] - h[1]), seed=0)
        self.assertTrue(r.available and r.causally_relevant and r.workspace_functional)
        self.assertEqual(r.verdict, "workspace_functional")
        self.assertEqual(r.write_swap_gain, 5.0)
        self.assertEqual(r.donor_incremental_gain, 2.5)
        self.assertTrue(r.margin_flipped)
        self.assertEqual(r.reversed_donor_gain, -2.5)
        self.assertEqual(r.donor_only_gain, 2.5)
        self.assertEqual(r.source_restore_gain, -2.5)
        self.assertEqual(r.failed_checks, [])
        self.assertIsNone(r.donor_score_verified)
        self.assertTrue(r.relative_write_supported)
        self.assertFalse(r.workspace_donor_confirmed)

    def test_existing_nonlinear_nonwritable_control(self):
        r = self.evaluate(lambda h: float(max(h[0], 0.0) if h[1] <= 0.1 else 2.5), seed=0)
        self.assertTrue(r.available)
        self.assertFalse(r.workspace_functional)
        self.assertEqual(r.donor_incremental_gain, -2.5)

    def test_existing_available_only_control(self):
        r = evaluate_workspace_tiers(self.hs + 3 * self.e[3], self.hd, self.rs, self.rd,
                                     lambda h: float(h[3]), seed=0)
        self.assertEqual(r.verdict, "available_only")

    def test_reverse_control_rejects_sign_insensitive_edit(self):
        r = self.evaluate(lambda h: h[0] - abs(h[1]))
        self.assertGreater(r.donor_incremental_gain, 0.1)
        self.assertEqual(r.donor_incremental_gain, r.reversed_donor_gain)
        self.assertIn("reversed_donor", r.failed_checks)
        self.assertFalse(r.workspace_functional)

    def test_wrong_concept_readout_rejects_nonspecific_write(self):
        r = self.evaluate(lambda h: h[0] - h[1] - h[2], negative_donor_readouts=[self.e[2]])
        self.assertEqual(r.wrong_donor_gains, [2.5])
        self.assertIn("wrong_donors", r.failed_checks)
        self.assertFalse(r.workspace_functional)

    def test_wrong_readout_norm_is_matched(self):
        r = self.evaluate(lambda h: h[0] - h[1], negative_donor_readouts=[1234 * self.e[2]])
        self.assertEqual(r.wrong_donor_gains, [0.0])
        self.assertTrue(r.workspace_functional)

    def test_separate_donor_target_score_confirms_true_write(self):
        r = self.evaluate(lambda h: h[0] - h[1], donor_score_fn=lambda h: h[1],
                          negative_donor_readouts=[self.e[2]])
        self.assertEqual(r.donor_score_increment, 2.5)
        self.assertTrue(r.donor_score_verified)
        self.assertTrue(r.workspace_functional)
        self.assertEqual(r.evidence_scope, "donor_score_confirmed")
        self.assertTrue(r.workspace_donor_confirmed)
        self.assertEqual(r.donor_score_wrong_gains, [0.0])

    def test_same_margin_but_only_source_score_decreases(self):
        margin = lambda h: h[0] - h[1]  # source score alone; donor logit is fixed
        relative = self.evaluate(margin)
        absolute = self.evaluate(margin, donor_score_fn=lambda h: 0.0)
        self.assertTrue(relative.workspace_functional)
        self.assertFalse(absolute.workspace_functional)
        self.assertFalse(absolute.donor_score_verified)
        self.assertEqual(absolute.donor_score_increment, 0.0)
        self.assertIn("absolute_donor_score", absolute.failed_checks)

    def test_strict_mode_requires_independent_donor_score(self):
        margin = lambda h: h[0] - h[1]
        strict = self.evaluate(margin, require_donor_score=True)
        self.assertTrue(strict.relative_write_supported)
        self.assertFalse(strict.workspace_functional)
        self.assertIn("absolute_donor_score", strict.failed_checks)
        verified = self.evaluate(margin, require_donor_score=True, donor_score_fn=lambda h: h[1])
        self.assertTrue(verified.workspace_functional)
        self.assertTrue(verified.workspace_donor_confirmed)

    def test_nonorthogonal_null_writes_preserve_source_component_and_norm(self):
        rd = 0.6 * self.rs + 0.8 * self.rd
        hd = 2.5 * rd
        seen = []

        def score(h):
            seen.append(h.copy())
            return h[0] - 1.5 * h[1]

        n = 99
        r = evaluate_workspace_tiers(self.hs, hd, self.rs, rd, score,
                                     n_random_controls=n, negative_donor_readouts=[self.e[2]])
        h_abl = self.hs - (self.hs @ self.rs) * self.rs
        delta = (hd @ rd) * rd
        for h in seen[-n:]:  # last n margin calls are matched donor controls
            self.assertAlmostEqual(float((h - h_abl) @ self.rs), float(delta @ self.rs))
            self.assertAlmostEqual(float(np.linalg.norm(h - h_abl)), float(np.linalg.norm(delta)))
        self.assertAlmostEqual(r.independent_donor_norm, 2.0)
        self.assertTrue(r.workspace_functional)

    def test_source_overlap_cannot_masquerade_as_donor_specificity(self):
        rd = -0.3 * self.rs + np.sqrt(0.91) * self.rd
        r = evaluate_workspace_tiers(self.hs, 2.5 * rd, self.rs, rd, lambda h: h[0])
        self.assertGreater(r.donor_incremental_gain, 0.1)
        self.assertIn("matched_random_donor", r.failed_checks)
        self.assertFalse(r.workspace_functional)

    def test_collinear_or_zero_donor_write_cannot_pass(self):
        for hd, rd in [(self.hs, self.rs), (-self.hs, -self.rs), (np.zeros(16), self.rd)]:
            with self.subTest(rd=rd, hd=hd):
                r = evaluate_workspace_tiers(self.hs, hd, self.rs, rd, lambda h: h[0])
                self.assertFalse(r.workspace_functional)
                self.assertIsNone(r.matched_donor_controls)
                self.assertIn("independent_donor_component", r.failed_checks)

    def test_low_control_count_fails_closed_and_preserves_old_control_means(self):
        r = self.evaluate(lambda h: h[0], n_random_controls=5, seed=0)
        self.assertTrue(np.isclose(r.ablation_random_drop, .1237, atol=5e-5))
        self.assertTrue(np.isclose(r.write_swap_random_gain, -.0066, atol=5e-5))
        self.assertFalse(r.random_control_resolution_sufficient)
        self.assertGreaterEqual(r.matched_donor_controls.tail_probability, 1 / 6)
        r = self.evaluate(lambda h: h[0] - h[1], n_random_controls=5)
        self.assertFalse(r.workspace_functional)
        self.assertFalse(r.causally_relevant)
        self.assertIn("control_resolution", r.failed_checks)

    def test_reference_summary_reproducible_and_serializable(self):
        kwargs = {"seed": 19, "donor_score_fn": lambda h: h[1]}
        r1 = self.evaluate(lambda h: h[0] - h[1], **kwargs)
        r2 = self.evaluate(lambda h: h[0] - h[1], **kwargs)
        self.assertEqual(r1.to_dict(), r2.to_dict())
        json.dumps(r1.to_dict(), allow_nan=False)
        s = r1.matched_donor_controls
        self.assertEqual(s.n, 99)
        self.assertGreaterEqual(s.tail_probability, 0.01)
        self.assertLessEqual(s.tail_probability, 0.05)
        self.assertGreater(s.excess_mean_ci[0], 0.1)
        self.assertLessEqual(s.excess_mean_ci[0], s.excess_mean_ci[1])

    def test_invalid_inputs_fail_explicitly(self):
        for kw in ({"n_random_controls": 0}, {"n_random_controls": 2.5},
                   {"alpha": 0}, {"alpha": 1}, {"swap_margin": -1},
                   {"avail_floor": np.nan}, {"n_bootstrap": 0}, {"n_bootstrap": 10},
                   {"negative_donor_readouts": [self.rs]}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.evaluate(lambda h: h[0], **kw)
        with self.assertRaises(ValueError):
            self.evaluate(lambda h: np.nan)
        with self.assertRaises(ValueError):
            self.evaluate(lambda h: h[0], donor_score_fn=lambda h: np.inf)
        for hd, rd in [(np.zeros(15), self.rd), (self.hd, np.zeros(16)),
                       (self.hd, np.full(16, np.nan))]:
            with self.subTest(hd=hd, rd=rd), self.assertRaises(ValueError):
                evaluate_workspace_tiers(self.hs, hd, self.rs, rd, lambda h: h[0])

    def test_callback_mutation_cannot_corrupt_interventions(self):
        def destructive(h):
            result = h[0] - h[1]
            h[:] = 900
            return result
        r = self.evaluate(destructive)
        self.assertTrue(r.workspace_functional)
        np.testing.assert_array_equal(self.hs, 2.5 * self.rs)

    def test_cohort_bootstrap_uses_independent_group_weights(self):
        pass_rep = self.evaluate(lambda h: h[0] - h[1])
        fail_rep = self.evaluate(lambda h: h[0])
        reports = [pass_rep, pass_rep, pass_rep, fail_rep]
        summary = summarize_workspace_cohort(reports, group_ids=["a", "a", "a", "b"])
        self.assertEqual(summary["n_pairs"], 4)
        self.assertEqual(summary["n_independent_groups"], 2)
        self.assertAlmostEqual(summary["mean_donor_incremental_gain"], 1.25)
        self.assertAlmostEqual(summary["workspace_pass_fraction"], 0.5)
        self.assertEqual(summary["mean_donor_incremental_gain_ci"], (0.0, 2.5))
        self.assertEqual(summary, summarize_workspace_cohort(reports, group_ids=["a", "a", "a", "b"]))
        with self.assertRaises(ValueError):
            summarize_workspace_cohort(reports, group_ids=["a"] * 4)
        with self.assertRaises(ValueError):
            summarize_workspace_cohort(reports, group_ids=["a"])
        old = WorkspaceTierReport(1, 1, 0, 1, 0, True, True, True, "workspace_functional")
        with self.assertRaises(ValueError):
            summarize_workspace_cohort([old, old])


if __name__ == "__main__":
    unittest.main()

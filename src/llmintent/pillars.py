"""Ten research pillars for the LLMIntent 1.10 suite."""

from __future__ import annotations

from typing import Any

PILLARS: dict[str, str] = {
    "semantic": "Extract meaning from weights and activations",
    "geometric": "Characterize latent representation spaces",
    "anatomical": "Discover functional computational organization",
    "circuit": "Trace feature-level computational mechanisms",
    "dynamical": "Model representation evolution",
    "causal": "Establish which mechanisms produce behavior",
    "behavioral": "Predict decisions and future actions",
    "control": "Modify computational behavior",
    "comparative": "Compare models and training checkpoints",
    "scientific": "Validate, reproduce, and falsify hypotheses",
}


def list_pillars() -> dict[str, str]:
    return dict(PILLARS)


def run_offline_pillar_smoke() -> dict[str, Any]:
    """Run the offline scientific core: ground truth, scientist, and model diff."""
    import numpy as np

    from llmintent.groundtruth import run_groundtruth_suite
    from llmintent.modeldiff import compare_models
    from llmintent.scientist import run_scientist

    gt = run_groundtruth_suite()
    observations = {
        "semantic_cosine": gt["semantic"]["cosine"],
        "circuit_drop": gt["arithmetic"]["base_accuracy"] - gt["arithmetic"]["circuit_ablation_accuracy"],
        "decoy_drop": gt["decoy"]["mean_output_change"],
        "workspace_transfer": gt["workspace"]["recovered"],
        "absent_search": not gt["absent"]["null_result"],
    }
    scientist = run_scientist(observations)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(20, 8))
    shifted = base + 0.05 * rng.normal(size=base.shape)
    diff = compare_models(base, shifted, n_features=8)
    return {
        "pillars": list_pillars(),
        "groundtruth_passed": gt["passed"],
        "scientist_retained": scientist.retained,
        "scientist_rejected": scientist.rejected,
        "modeldiff_delta": diff.checkpoint_delta,
    }

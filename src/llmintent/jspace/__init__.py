"""J-space: verbalizable intent decoding inspired by Anthropic's Jacobian lens.

References:
- Gurnee et al., "Verbalizable Representations Form a Global Workspace in Language Models" (2026)
- Ayonrinde & Lindsey, "The J++ Lens" (Oct 2026)
- Fields Institute AI Safety, "The Centered J-Lens" (Nov/Dec 2026)
- "Verbalizable Representations Emerge Before Workspace Functions in Language Models" (arXiv:2612.06539, Dec 2026)
"""

from llmintent.jspace.decode import (
    IntentToken,
    centered_j_decode,
    centered_j_decode_from_arrays,
    centered_jspace_occupancy,
    decode_intents,
    logit_lens_decode,
)
from llmintent.jspace.decompose import SparseIntent, sparse_intent_decomposition
from llmintent.jspace.regimes import LayerRegime, classify_layer_regimes
from llmintent.jspace.trace import IntentTrace, build_intent_trace
from llmintent.jspace.transport import (
    JPPTransportMaps,
    TransportMaps,
    compute_corpus_residual_means,
    fit_centered_jpp_from_arrays,
    fit_jpp_transport_maps,
    fit_transport_maps,
)
from llmintent.jspace.workspace_eval import (
    ControlSummary,
    WorkspaceTierReport,
    evaluate_workspace_batch,
    evaluate_workspace_tiers,
    summarize_workspace_cohort,
)
from llmintent.jspace.workspace_model import WorkspaceModelPair, workspace_model_pair
from llmintent.jspace.workspace_report import render_workspace_html
from llmintent.jspace.workspace_study import (
    WorkspaceCase,
    WorkspaceConfig,
    load_workspace_cases,
    run_workspace_study,
    workspace_demo,
)

__all__ = [
    "ControlSummary",
    "IntentToken",
    "IntentTrace",
    "JPPTransportMaps",
    "LayerRegime",
    "SparseIntent",
    "TransportMaps",
    "WorkspaceCase",
    "WorkspaceConfig",
    "WorkspaceModelPair",
    "WorkspaceTierReport",
    "build_intent_trace",
    "centered_j_decode",
    "centered_j_decode_from_arrays",
    "centered_jspace_occupancy",
    "classify_layer_regimes",
    "compute_corpus_residual_means",
    "decode_intents",
    "evaluate_workspace_batch",
    "evaluate_workspace_tiers",
    "fit_centered_jpp_from_arrays",
    "fit_jpp_transport_maps",
    "fit_transport_maps",
    "load_workspace_cases",
    "logit_lens_decode",
    "render_workspace_html",
    "run_workspace_study",
    "sparse_intent_decomposition",
    "summarize_workspace_cohort",
    "workspace_demo",
    "workspace_model_pair",
]

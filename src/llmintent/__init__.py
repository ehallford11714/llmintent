"""LLMIntent — semantic extraction and intent analysis for transformer LLMs."""

from llmintent.activation import activation_summary, identify_activation_layers
from llmintent.analyzer import AnalysisReport, LLMIntentAnalyzer
from llmintent.compaction import CompactionAnalyzer
from llmintent.cognitive import CognitiveModuleProfile, build_cognitive_module_profile
from llmintent.heighten import (
    FocusMetrics,
    HeightenedReasoningFramework,
    HeightenedReasoningResult,
    RetraceMode,
    heighten_reasoning,
)
from llmintent.jspace import (
    IntentTrace,
    JPPTransportMaps,
    TransportMaps,
    WorkspaceCase,
    WorkspaceConfig,
    WorkspaceTierReport,
    build_intent_trace,
    centered_j_decode,
    classify_layer_regimes,
    evaluate_workspace_batch,
    evaluate_workspace_tiers,
    fit_centered_jpp_from_arrays,
    fit_jpp_transport_maps,
    fit_transport_maps,
    load_workspace_cases,
    render_workspace_html,
    run_workspace_study,
    summarize_workspace_cohort,
    workspace_demo,
    workspace_model_pair,
)
from llmintent.kernels import minimize_twin_barlow, per_layer_kl_profile
from llmintent.layers import build_layer_correspondence_map, summarize_layer_bands
from llmintent.metrics import calculate_sso_score, kl_divergence, shannon_entropy
from llmintent.query import ConceptQueryResult, query_concept_in_trajectory, query_concepts_batch
from llmintent.trajectory import TrajectoryMapping, build_trajectory_mapping
from llmintent.benchmark import (
    AblationCondition,
    BenchmarkRunConfig,
    HellaSwagBenchmarkRunner,
    RetraceStore,
    list_slms,
    parse_conditions,
    prepare_slm_comparison,
)
from llmintent.live import (
    LiveIntentPipeline,
    LiveSessionConfig,
    list_live_models,
)
from llmintent.retracement import (
    RetracementConfig,
    RetracementMode,
    RetracementTransformer,
    run_retracement_ablation,
)
from llmintent.suite import (
    get_model_spec,
    list_models,
    load_suite_model,
    resolve_model_id,
)
from llmintent.anatomy import (
    Anatomy,
    AnatomyReport,
    compile_regions,
    draft_anatomy_report,
    map_anatomy,
    trajectory,
    trace_prompt,
    what_region_does,
)
from llmintent.entity import PersistenceReport, persist_entities
from llmintent.persistbind import BindReport, BoundState, PersistenceBinder, persistence_bind
from llmintent.instream import bind_positions, bind_within_stream, forward_within
from llmintent.memslot import attach_memory_slot
from llmintent.worldfile import WorldFile, apply_world
from llmintent.predictbind import bayes_inform, greedy_generate, predict_from_bind
from llmintent.spike import SpikeConfig, SpikePotentialBank, node_adjoint
from llmintent.directions import (
    DiscriminantFamily,
    ReadWriteSelection,
    fit_discriminant_family,
    fit_linear_transfer_map,
    select_read_write_directions,
    transfer_probe_direction,
    transfer_steer_direction,
)
from llmintent.monitors import (
    AxialProbe,
    LinearEnsembleProbe,
    MLPEnsembleProbe,
    TemporalSpikeMonitor,
    evaluate_prefill_contrast,
    fit_axial_probe,
)
from llmintent.actuation import (
    MultiHorizonPlanProbe,
    PRISMTransfer,
    ToolCallSuppressionVector,
    ToolPrototypeBank,
    detect_refusal_tool_split,
    extract_tool_call_vector,
)
from llmintent.user_model import (
    BeliefStateProbe,
    TripartiteIntentReport,
    UserModelBSD,
    decompose_tripartite_intent,
    user_intent_refusal_audit,
)
from llmintent.anatomy.attribution import (
    NativeAttributionResult,
    compare_probe_vs_attribution,
    intervention_attribution_scores,
    localize_native_units_ig4,
)
from llmintent.live.monitor_runtime import (
    BooleanCircuitMonitor,
    LiveMonitorRouter,
    MonitorPointSpec,
    MonitorSignal,
    load_monitor_specs,
)
from llmintent.circuits import (
    AttributionGraph,
    CrossLayerTranscoder,
    feature_attribution_graph,
    fit_cross_layer_transcoder,
)
from llmintent.dynamic_anatomy import DynamicAnatomyReport, build_dynamic_anatomy
from llmintent.groundtruth import SparseGroundTruthModel, run_groundtruth_suite
from llmintent.modeldiff import ModelDiffReport, compare_models
from llmintent.pillars import list_pillars, run_offline_pillar_smoke
from llmintent.scientist import ScientistReport, run_scientist
from llmintent.science import (
    causal_abstraction_score,
    fit_sparse_dictionary,
    interchange_intervention,
)
from llmintent.agents import list_agents, run_agent, run_all_agents
from llmintent.faithful import run_faithful_circuit_suite
from llmintent.hardware import feasibility_plan, probe_hardware
from llmintent.iterate import run_iterative_build
from llmintent.localize import run_localization_suite
from llmintent.scope import open_problems, run_scope_suite
from llmintent.internal_logits import interpret_logit_stack, run_internal_logit_demo
from llmintent.autopsy import run_autopsy_suite, study_in_isolation
from llmintent.shift import run_shift_suite, distribution_impact
from llmintent.surgery import run_surgery_suite
from llmintent.lens import lens_from_bundle, paired_patch_experiment
from mechcore.suite import run_mechcore_suite

__all__ = [
    "AnalysisReport",
    "AnatomyReport",
    "CognitiveModuleProfile",
    "AblationCondition",
    "BenchmarkRunConfig",
    "CompactionAnalyzer",
    "ConceptQueryResult",
    "FocusMetrics",
    "HellaSwagBenchmarkRunner",
    "HeightenedReasoningFramework",
    "HeightenedReasoningResult",
    "IntentTrace",
    "LLMIntentAnalyzer",
    "LiveIntentPipeline",
    "LiveSessionConfig",
    "RetraceStore",
    "RetraceMode",
    "RetracementConfig",
    "RetracementMode",
    "RetracementTransformer",
    "TrajectoryMapping",
    "TransportMaps",
    "VisualizationSuite",
    "activation_summary",
    "build_cognitive_module_profile",
    "build_intent_trace",
    "build_layer_correspondence_map",
    "build_trajectory_mapping",
    "calculate_sso_score",
    "classify_layer_regimes",
    "compile_regions",
    "draft_anatomy_report",
    "fit_transport_maps",
    "get_model_spec",
    "heighten_reasoning",
    "identify_activation_layers",
    "kl_divergence",
    "list_models",
    "load_suite_model",
    "minimize_twin_barlow",
    "list_live_models",
    "list_slms",
    "map_anatomy",
    "Anatomy",
    "parse_conditions",
    "persist_entities",
    "PersistenceReport",
    "persistence_bind",
    "PersistenceBinder",
    "BindReport",
    "BoundState",
    "bind_positions",
    "bind_within_stream",
    "forward_within",
    "attach_memory_slot",
    "WorldFile",
    "apply_world",
    "predict_from_bind",
    "bayes_inform",
    "greedy_generate",
    "SpikeConfig",
    "SpikePotentialBank",
    "node_adjoint",
    "JPPTransportMaps",
    "WorkspaceTierReport",
    "WorkspaceCase",
    "WorkspaceConfig",
    "evaluate_workspace_batch",
    "load_workspace_cases",
    "run_workspace_study",
    "summarize_workspace_cohort",
    "workspace_demo",
    "workspace_model_pair",
    "render_workspace_html",
    "centered_j_decode",
    "evaluate_workspace_tiers",
    "fit_centered_jpp_from_arrays",
    "fit_jpp_transport_maps",
    "DiscriminantFamily",
    "ReadWriteSelection",
    "fit_discriminant_family",
    "fit_linear_transfer_map",
    "select_read_write_directions",
    "transfer_probe_direction",
    "transfer_steer_direction",
    "AxialProbe",
    "LinearEnsembleProbe",
    "MLPEnsembleProbe",
    "TemporalSpikeMonitor",
    "evaluate_prefill_contrast",
    "fit_axial_probe",
    "MultiHorizonPlanProbe",
    "PRISMTransfer",
    "ToolCallSuppressionVector",
    "ToolPrototypeBank",
    "detect_refusal_tool_split",
    "extract_tool_call_vector",
    "BeliefStateProbe",
    "TripartiteIntentReport",
    "UserModelBSD",
    "decompose_tripartite_intent",
    "user_intent_refusal_audit",
    "NativeAttributionResult",
    "compare_probe_vs_attribution",
    "intervention_attribution_scores",
    "localize_native_units_ig4",
    "BooleanCircuitMonitor",
    "LiveMonitorRouter",
    "MonitorPointSpec",
    "MonitorSignal",
    "load_monitor_specs",
    "AttributionGraph",
    "CrossLayerTranscoder",
    "feature_attribution_graph",
    "fit_cross_layer_transcoder",
    "DynamicAnatomyReport",
    "build_dynamic_anatomy",
    "SparseGroundTruthModel",
    "run_groundtruth_suite",
    "ModelDiffReport",
    "compare_models",
    "list_pillars",
    "run_offline_pillar_smoke",
    "ScientistReport",
    "run_scientist",
    "causal_abstraction_score",
    "fit_sparse_dictionary",
    "interchange_intervention",
    "list_agents",
    "run_agent",
    "run_all_agents",
    "run_faithful_circuit_suite",
    "feasibility_plan",
    "probe_hardware",
    "run_iterative_build",
    "run_localization_suite",
    "open_problems",
    "run_scope_suite",
    "interpret_logit_stack",
    "run_internal_logit_demo",
    "run_autopsy_suite",
    "study_in_isolation",
    "run_shift_suite",
    "distribution_impact",
    "run_surgery_suite",
    "run_mechcore_suite",
    "lens_from_bundle",
    "paired_patch_experiment",
    "trace_prompt",
    "trajectory",
    "prepare_slm_comparison",
    "per_layer_kl_profile",
    "query_concept_in_trajectory",
    "query_concepts_batch",
    "resolve_model_id",
    "run_retracement_ablation",
    "shannon_entropy",
    "summarize_layer_bands",
    "what_region_does",
]


def __getattr__(name: str):
    if name == "VisualizationSuite":
        from llmintent.viz import VisualizationSuite as _VisualizationSuite

        return _VisualizationSuite
    raise AttributeError(f"module 'llmintent' has no attribute {name!r}")


__version__ = "1.19.0rc1"

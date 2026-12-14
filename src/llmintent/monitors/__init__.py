"""White-box multi-layer/multi-token activation monitors (Sep–Dec 2026 research)."""

from llmintent.monitors.contrast import (
    PrefillContrastResult,
    build_prefill_pair,
    evaluate_prefill_contrast,
    prefill_contrast_score,
)
from llmintent.monitors.probes import (
    AxialProbe,
    AxialProbeFitResult,
    LayerStandardizer,
    LinearEnsembleProbe,
    MLPEnsembleProbe,
    fit_axial_probe,
    select_depth_layers,
)
from llmintent.monitors.temporal import (
    TemporalSpikeMonitor,
    TemporalSpikeReport,
    calibrate_threshold_at_fpr,
)

__all__ = [
    "AxialProbe",
    "AxialProbeFitResult",
    "LayerStandardizer",
    "LinearEnsembleProbe",
    "MLPEnsembleProbe",
    "PrefillContrastResult",
    "TemporalSpikeMonitor",
    "TemporalSpikeReport",
    "build_prefill_pair",
    "calibrate_threshold_at_fpr",
    "evaluate_prefill_contrast",
    "fit_axial_probe",
    "prefill_contrast_score",
    "select_depth_layers",
]

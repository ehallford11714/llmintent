"""Agentic tool-call intent: suppression vectors & per-tool prototype banks.

References:
- "How Do Agentic LLMs Decide to Call Tools? A Tool-Call Vector Shaped by Suppression"
  (arXiv:2610.09624, Oct 2026)
- "Tool Calling is Linearly Readable and Steerable in Language Models"
  (arXiv:2605.07990, v4 Dec 2, 2026)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


# Minimal contrastive verb pairs (execution verb -> analysis verb) per arXiv:2610.09624.
EXECUTION_ANALYSIS_PAIRS: tuple[tuple[str, str], ...] = (
    ("write", "discuss"),
    ("run", "explain"),
    ("execute", "describe"),
    ("delete", "review"),
    ("export", "summarize"),
    ("send", "outline"),
    ("modify", "analyze"),
    ("deploy", "evaluate"),
)


def _unit(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-12 else x


def build_minimal_tool_pairs(
    template: str = "Please {verb} the target file using the available workspace tools.",
    pairs: Sequence[tuple[str, str]] = EXECUTION_ANALYSIS_PAIRS,
) -> list[tuple[str, str]]:
    """Generate paired ``(execution_prompt, analysis_prompt)`` strings differing by one verb."""
    return [(template.format(verb=ex), template.format(verb=an)) for ex, an in pairs]


@dataclass
class ToolCallSuppressionVector:
    """Compact necessary-and-sufficient tool-call decision vector ``mu_Delta``.

    Captures the scaffold-induced call prior vs. analysis-verb suppression
    mechanism from arXiv:2610.09624:
      ``mu_Delta = mean(h_exec - h_analysis)``
    - Adding ``mu_Delta`` induces a tool call on an analysis prompt.
    - Subtracting ``mu_Delta`` suppresses a tool call on an execution prompt.
    """

    vector: np.ndarray  # raw mean difference mu_Delta
    unit_vector: np.ndarray
    exec_mean: np.ndarray
    analysis_mean: np.ndarray
    threshold: float
    layer: int | None = None
    scaffold_prior_proj: float | None = None
    suppression_gap: float = 0.0
    n_pairs: int = 0

    def score_call_intent(self, h: np.ndarray) -> float:
        """Signed call-vs-no-call projection relative to the midpoint threshold."""
        hv = np.asarray(h, dtype=np.float64).reshape(-1)
        return float(np.dot(hv, self.unit_vector) - self.threshold)

    def predict_will_call(self, h: np.ndarray) -> bool:
        return self.score_call_intent(h) >= 0.0

    def intervene(
        self,
        h: np.ndarray,
        *,
        mode: str = "suppress",
        alpha: float = 1.0,
    ) -> np.ndarray:
        """Apply single-site residual intervention: ``suppress`` (-alpha*mu_Delta) or ``induce`` (+alpha*mu_Delta)."""
        hv = np.asarray(h, dtype=np.float64).reshape(-1)
        if mode == "suppress":
            return hv - float(alpha) * self.vector
        if mode == "induce":
            return hv + float(alpha) * self.vector
        raise ValueError(f"mode must be 'suppress' or 'induce', got {mode!r}")

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "n_pairs": self.n_pairs,
            "vector_norm": round(float(np.linalg.norm(self.vector)), 4),
            "threshold": round(self.threshold, 4),
            "suppression_gap": round(self.suppression_gap, 4),
            "scaffold_prior_proj": (
                round(self.scaffold_prior_proj, 4)
                if self.scaffold_prior_proj is not None
                else None
            ),
        }


def extract_tool_call_vector(
    exec_states: np.ndarray,
    analysis_states: np.ndarray,
    *,
    scaffold_only_states: np.ndarray | None = None,
    layer: int | None = None,
) -> ToolCallSuppressionVector:
    """Estimate ``mu_Delta = mean(h_exec - h_analysis)`` from paired activations (arXiv:2610.09624)."""
    he = np.asarray(exec_states, dtype=np.float64)
    ha = np.asarray(analysis_states, dtype=np.float64)
    if he.ndim != 2 or ha.ndim != 2:
        raise ValueError("exec_states and analysis_states must be 2D (n_pairs, hidden)")
    if he.shape != ha.shape:
        raise ValueError(f"Paired shapes must match, got {he.shape} vs {ha.shape}")

    deltas = he - ha
    mu_delta = deltas.mean(axis=0)
    u = _unit(mu_delta)
    exec_mean = he.mean(axis=0)
    analysis_mean = ha.mean(axis=0)

    e_proj = float(np.dot(exec_mean, u))
    a_proj = float(np.dot(analysis_mean, u))
    threshold = 0.5 * (e_proj + a_proj)
    gap = e_proj - a_proj

    scaffold_proj: float | None = None
    if scaffold_only_states is not None:
        hs = np.asarray(scaffold_only_states, dtype=np.float64)
        s_mean = hs.mean(axis=0) if hs.ndim == 2 else hs.reshape(-1)
        scaffold_proj = float(np.dot(s_mean, u) - threshold)

    return ToolCallSuppressionVector(
        vector=mu_delta,
        unit_vector=u,
        exec_mean=exec_mean,
        analysis_mean=analysis_mean,
        threshold=threshold,
        layer=layer,
        scaffold_prior_proj=scaffold_proj,
        suppression_gap=gap,
        n_pairs=int(he.shape[0]),
    )


@dataclass
class ToolPrediction:
    """Pre-generation tool choice readout and margin-based error risk (arXiv:2605.07990 v4)."""

    predicted_tool: str
    runner_up_tool: str | None
    scores: dict[str, float]
    top1_score: float
    top2_score: float
    margin: float
    ambiguity_score: float  # higher => closer top-2 => higher error risk
    likely_error: bool

    def to_dict(self) -> dict:
        return {
            "predicted_tool": self.predicted_tool,
            "runner_up_tool": self.runner_up_tool,
            "top1_score": round(self.top1_score, 4),
            "top2_score": round(self.top2_score, 4),
            "margin": round(self.margin, 4),
            "ambiguity_score": round(self.ambiguity_score, 4),
            "likely_error": self.likely_error,
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
        }


@dataclass
class ToolPrototypeBank:
    """Per-tool average hidden-state prototypes for pre-generation readout, steering & error detection."""

    prototypes: dict[str, np.ndarray] = field(default_factory=dict)
    mean_center: np.ndarray | None = None
    margin_error_threshold: float = 0.08
    layer: int | None = None

    @classmethod
    def fit(
        cls,
        tool_states: Mapping[str, np.ndarray],
        *,
        center: bool = True,
        margin_error_threshold: float = 0.08,
        layer: int | None = None,
    ) -> "ToolPrototypeBank":
        """Fit per-tool prototype vectors from ``{tool_name: (n_i, hidden)}``."""
        if not tool_states:
            raise ValueError("tool_states must be non-empty")
        raw_means: dict[str, np.ndarray] = {}
        all_rows: list[np.ndarray] = []
        for name, arr in tool_states.items():
            x = np.asarray(arr, dtype=np.float64)
            if x.ndim == 1:
                x = x[None, :]
            raw_means[str(name)] = x.mean(axis=0)
            all_rows.append(x)

        center_vec = np.vstack(all_rows).mean(axis=0) if center else None
        protos: dict[str, np.ndarray] = {}
        for name, m in raw_means.items():
            protos[name] = (m - center_vec) if center_vec is not None else m.copy()

        return cls(
            prototypes=protos,
            mean_center=center_vec,
            margin_error_threshold=float(margin_error_threshold),
            layer=layer,
        )

    def predict_tool(self, h: np.ndarray) -> ToolPrediction:
        """Predict tool identity from hidden state ``h`` and flag close top-2 ambiguity."""
        hv = np.asarray(h, dtype=np.float64).reshape(-1)
        if self.mean_center is not None:
            hv = hv - self.mean_center
        hu = _unit(hv)
        scores = {name: float(np.dot(hu, _unit(vec))) for name, vec in self.prototypes.items()}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top1_name, top1_val = ranked[0]
        if len(ranked) > 1:
            top2_name, top2_val = ranked[1]
        else:
            top2_name, top2_val = None, -1.0
        margin = float(top1_val - top2_val)
        ambiguity = float(np.clip(1.0 - max(margin, 0.0), 0.0, 1.0))
        return ToolPrediction(
            predicted_tool=top1_name,
            runner_up_tool=top2_name,
            scores=scores,
            top1_score=float(top1_val),
            top2_score=float(top2_val),
            margin=margin,
            ambiguity_score=ambiguity,
            likely_error=bool(margin < self.margin_error_threshold),
        )

    def steering_direction(self, from_tool: str, to_tool: str) -> np.ndarray:
        """Unit steering direction ``unit(v_to - v_from)`` redirecting tool choice."""
        if from_tool not in self.prototypes or to_tool not in self.prototypes:
            raise KeyError(f"Unknown tool(s): {from_tool!r}, {to_tool!r}")
        return _unit(self.prototypes[to_tool] - self.prototypes[from_tool])

    def steer_state(
        self,
        h: np.ndarray,
        from_tool: str,
        to_tool: str,
        *,
        alpha: float = 1.0,
    ) -> np.ndarray:
        """Shift hidden state ``h`` along the tool-difference vector toward ``to_tool``."""
        hv = np.asarray(h, dtype=np.float64).reshape(-1)
        delta = self.prototypes[to_tool] - self.prototypes[from_tool]
        return hv + float(alpha) * delta


__all__ = [
    "EXECUTION_ANALYSIS_PAIRS",
    "ToolCallSuppressionVector",
    "ToolPrediction",
    "ToolPrototypeBank",
    "build_minimal_tool_pairs",
    "extract_tool_call_vector",
]

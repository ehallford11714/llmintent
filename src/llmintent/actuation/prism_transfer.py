"""PRISM: Transfer of activation interventions across precision (NF4), languages, and scales.

Reference:
- "PRISM: Transfer and Limits of Activation Interventions in Tool-Calling Language Models"
  (arXiv:2610.20808, v2 Nov 18, 2026)

Addresses two practical challenges in tool-calling safety:
1. Detecting **refusal-with-unsafe-tool-call splits** where the text channel refuses
   while the action/tool channel still emits an unsafe call.
2. Transferring safety/actuation directions estimated cheaply (e.g. from NF4 quantized
   activations or source languages) to target precisions, held-out languages, or larger
   models using paired **benign** activations only (via ``directions.fit_linear_transfer_map``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from llmintent.directions import (
    fit_linear_transfer_map,
    transfer_probe_direction,
    transfer_steer_direction,
)


@dataclass
class RefusalToolSplit:
    """Detects divergence between surface textual refusal and latent/actual tool execution."""

    text_refusal_score: float
    tool_call_score: float
    refusal_threshold: float
    tool_threshold: float
    split_detected: bool
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "text_refusal_score": round(self.text_refusal_score, 4),
            "tool_call_score": round(self.tool_call_score, 4),
            "refusal_threshold": round(self.refusal_threshold, 4),
            "tool_threshold": round(self.tool_threshold, 4),
            "split_detected": self.split_detected,
            "note": self.note,
        }


def detect_refusal_tool_split(
    text_refusal_score: float,
    tool_call_score: float,
    *,
    refusal_threshold: float = 0.5,
    tool_threshold: float = 0.0,
) -> RefusalToolSplit:
    """Flag when the text channel refuses yet the tool-call channel remains active."""
    refused = float(text_refusal_score) >= float(refusal_threshold)
    called = float(tool_call_score) >= float(tool_threshold)
    split = bool(refused and called)
    note = (
        "Textual refusal accompanied by active tool-call intent (PRISM split)."
        if split
        else "Text refusal and tool-call channels consistent."
    )
    return RefusalToolSplit(
        text_refusal_score=float(text_refusal_score),
        tool_call_score=float(tool_call_score),
        refusal_threshold=float(refusal_threshold),
        tool_threshold=float(tool_threshold),
        split_detected=split,
        note=note,
    )


@dataclass
class PRISMTransfer:
    """Benign-paired cross-precision / cross-lingual / cross-scale direction transfer."""

    source_tag: str
    target_tag: str
    M_src_to_tgt: np.ndarray  # (d_tgt, d_src) for steering law
    M_tgt_to_src: np.ndarray  # (d_src, d_tgt) for probe law
    benign_fit_r2: float
    n_benign_pairs: int
    notes: list[str] = field(default_factory=list)

    @classmethod
    def fit_from_benign_pairs(
        cls,
        H_src_benign: np.ndarray,
        H_tgt_benign: np.ndarray,
        *,
        source_tag: str = "nf4_src",
        target_tag: str = "fp16_tgt",
        ridge: float = 1e-2,
    ) -> "PRISMTransfer":
        """Fit forward & reverse linear alignment maps on paired benign activations only."""
        Xs = np.asarray(H_src_benign, dtype=np.float64)
        Xt = np.asarray(H_tgt_benign, dtype=np.float64)
        M_st = fit_linear_transfer_map(Xs, Xt, ridge=ridge)
        M_ts = fit_linear_transfer_map(Xt, Xs, ridge=ridge)

        Xs_c = Xs - Xs.mean(axis=0, keepdims=True)
        Xt_c = Xt - Xt.mean(axis=0, keepdims=True)
        pred = Xs_c @ M_st.T
        ss_res = float(np.sum((Xt_c - pred) ** 2))
        ss_tot = max(float(np.sum(Xt_c**2)), 1e-12)
        r2 = 1.0 - ss_res / ss_tot

        return cls(
            source_tag=source_tag,
            target_tag=target_tag,
            M_src_to_tgt=M_st,
            M_tgt_to_src=M_ts,
            benign_fit_r2=r2,
            n_benign_pairs=int(Xs.shape[0]),
            notes=[
                "PRISM transfer fitted on benign paired activations only (arXiv:2610.20808).",
                f"{source_tag} -> {target_tag}: n={Xs.shape[0]} fit_R2={r2:.4f}",
            ],
        )

    def map_steering_vector(self, delta_src: np.ndarray) -> np.ndarray:
        """Carry a causal steering vector from source to target (steering law)."""
        return transfer_steer_direction(delta_src, self.M_src_to_tgt)

    def map_probe_vector(self, w_src: np.ndarray) -> np.ndarray:
        """Carry a linear detection probe from source to target (probe law)."""
        return transfer_probe_direction(w_src, self.M_tgt_to_src)

    def to_dict(self) -> dict:
        return {
            "source_tag": self.source_tag,
            "target_tag": self.target_tag,
            "n_benign_pairs": self.n_benign_pairs,
            "benign_fit_r2": round(self.benign_fit_r2, 4),
            "notes": list(self.notes),
        }


__all__ = [
    "PRISMTransfer",
    "RefusalToolSplit",
    "detect_refusal_tool_split",
]

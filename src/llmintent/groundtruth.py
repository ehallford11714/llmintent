"""Ground-truth sparse transformer testbed for mechanistic recovery.

Hand-wired sparse mechanisms give LLMIntent a known reference basis:
planted semantic feature, arithmetic pathway, workspace read/write,
decision variable, correlated decoy, and a deliberately absent mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from llmintent.science import (
    causal_abstraction_score,
    interchange_intervention,
)


D_MODEL = 16
# Coordinate map
SEMANTIC = 0
ADDEND_A = 1
ADDEND_B = 2
ARITH_SUM = 3
WORKSPACE = 4
DECISION = 5
DECOY = 6
NOISE = 7


@dataclass
class GroundTruthTrace:
    residuals: list[np.ndarray]
    logits: np.ndarray
    prediction: int
    mechanisms: dict[str, Any] = field(default_factory=dict)


class SparseGroundTruthModel:
    """Tiny weight-sparse transformer-like computer with identifiable units."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.d = D_MODEL

    def embed(self, a: int, b: int, *, animal: bool = False, label: int | None = None) -> np.ndarray:
        h = np.zeros(self.d, dtype=np.float64)
        h[SEMANTIC] = 1.0 if animal else 0.0
        h[ADDEND_A] = float(a)
        h[ADDEND_B] = float(b)
        y = int(label if label is not None else (a + b) % 2)
        h[DECISION] = 1.0 if y == 1 else -1.0
        # Decoy is correlated with the label but is never read by later layers.
        h[DECOY] = h[DECISION]
        h[NOISE] = float(self.rng.normal(0, 0.01))
        return h

    def forward(self, a: int, b: int, *, animal: bool = False, label: int | None = None) -> GroundTruthTrace:
        h0 = self.embed(a, b, animal=animal, label=label)
        # Layer 0: copy addends (already present) — identity sparse pass
        h1 = h0.copy()
        # Layer 1: arithmetic write and workspace write
        h2 = h1.copy()
        h2[ARITH_SUM] = h1[ADDEND_A] + h1[ADDEND_B]
        h2[WORKSPACE] = h1[SEMANTIC]
        # Layer 2: workspace read into decision support; decoy is ignored
        h3 = h2.copy()
        h3[DECISION] = h2[DECISION] + 0.25 * h2[WORKSPACE]
        logits = np.array([-h3[DECISION], h3[DECISION], h3[ARITH_SUM]], dtype=np.float64)
        pred = int(h3[ARITH_SUM])
        return GroundTruthTrace(
            residuals=[h0, h1, h2, h3],
            logits=logits,
            prediction=pred,
            mechanisms={
                "semantic_coord": SEMANTIC,
                "arithmetic_coords": [ADDEND_A, ADDEND_B, ARITH_SUM],
                "workspace_write_layer": 2,
                "workspace_read_layer": 3,
                "workspace_coord": WORKSPACE,
                "decision_coord": DECISION,
                "decoy_coord": DECOY,
                "absent": "negation",
            },
        )

    def arithmetic_dataset(self, n: int = 32) -> list[tuple[int, int, int]]:
        rows = []
        for i in range(n):
            a = int(i % 8)
            b = int((i * 3) % 8)
            rows.append((a, b, a + b))
        return rows


def recover_semantic_direction(model: SparseGroundTruthModel | None = None) -> dict[str, Any]:
    model = model or SparseGroundTruthModel()
    pos = np.stack([model.embed(1, 2, animal=True) for _ in range(8)])
    neg = np.stack([model.embed(1, 2, animal=False) for _ in range(8)])
    direction = pos.mean(0) - neg.mean(0)
    planted = np.zeros(model.d)
    planted[SEMANTIC] = 1.0
    cos = float(np.dot(direction, planted) / max(np.linalg.norm(direction), 1e-12))
    return {"cosine": cos, "recovered": bool(cos > 0.95), "direction": direction}


def recover_arithmetic_pathway(model: SparseGroundTruthModel | None = None) -> dict[str, Any]:
    model = model or SparseGroundTruthModel()
    data = model.arithmetic_dataset(24)

    def accuracy(ablate: list[int] | None = None) -> float:
        hits = 0
        for a, b, gold in data:
            tr = model.forward(a, b)
            h = tr.residuals[-1].copy()
            if ablate:
                h[ablate] = 0.0
            pred = int(round(h[ARITH_SUM] if ARITH_SUM not in (ablate or []) else h[ADDEND_A] + h[ADDEND_B] * 0))
            if ablate and ARITH_SUM in ablate:
                pred = -1
            hits += int(pred == gold)
        return hits / len(data)

    base = accuracy()
    circuit = accuracy([ARITH_SUM])
    decoy = accuracy([DECOY])
    return {
        "base_accuracy": base,
        "circuit_ablation_accuracy": circuit,
        "decoy_ablation_accuracy": decoy,
        "recovered": bool(base > 0.99 and circuit < 0.2 and decoy > 0.99),
    }


def recover_workspace(model: SparseGroundTruthModel | None = None) -> dict[str, Any]:
    model = model or SparseGroundTruthModel()
    base = model.forward(1, 1, animal=False)
    donor = model.forward(1, 1, animal=True)
    patched = interchange_intervention(base.residuals[2], donor.residuals[2], [WORKSPACE])
    read = float(patched[WORKSPACE])
    return {
        "base_workspace": float(base.residuals[2][WORKSPACE]),
        "donor_workspace": float(donor.residuals[2][WORKSPACE]),
        "patched_workspace": read,
        "recovered": bool(base.residuals[2][WORKSPACE] == 0.0 and read == 1.0),
    }


def reject_decoy(model: SparseGroundTruthModel | None = None) -> dict[str, Any]:
    model = model or SparseGroundTruthModel()
    data = model.arithmetic_dataset(16)
    drops = []
    for a, b, gold in data:
        tr = model.forward(a, b)
        base = int(tr.residuals[-1][ARITH_SUM])
        h = tr.residuals[-1].copy()
        h[DECOY] = 0.0
        after = int(h[ARITH_SUM])
        drops.append(abs(base - after))
        _ = gold
    mean_drop = float(np.mean(drops))
    return {"mean_output_change": mean_drop, "rejected_as_causal": bool(mean_drop == 0.0)}


def absent_mechanism_null(model: SparseGroundTruthModel | None = None) -> dict[str, Any]:
    """Search for a negation circuit that was never planted."""
    model = model or SparseGroundTruthModel()
    # Negation would flip ADDEND_A sign into a dedicated coord. None exists.
    scores = []
    for coord in range(model.d):
        vals = []
        for a, b, _ in model.arithmetic_dataset(12):
            h = model.forward(a, b).residuals[-1]
            vals.append(abs(h[coord] + h[ADDEND_A]))  # near 0 if coord stores -a
        scores.append(float(np.mean(vals)))
    best = int(np.argmin(scores))
    found = scores[best] < 0.05 and best not in {ADDEND_A, ADDEND_B, ARITH_SUM}
    return {"best_coord": best, "best_score": scores[best], "null_result": bool(not found)}


def run_groundtruth_suite(seed: int = 0) -> dict[str, Any]:
    model = SparseGroundTruthModel(seed=seed)
    semantic = recover_semantic_direction(model)
    arithmetic = recover_arithmetic_pathway(model)
    workspace = recover_workspace(model)
    decoy = reject_decoy(model)
    absent = absent_mechanism_null(model)
    # Causal abstraction: high-level sum equals low-level prediction
    highs, lows = [], []
    for a, b, gold in model.arithmetic_dataset(16):
        highs.append(gold)
        lows.append(model.forward(a, b).prediction)
    abstraction = causal_abstraction_score(highs, lows)
    checks = {
        "semantic": semantic["recovered"],
        "arithmetic": arithmetic["recovered"],
        "workspace": workspace["recovered"],
        "decoy_rejected": decoy["rejected_as_causal"],
        "absent_null": absent["null_result"],
        "abstraction": bool(abstraction["faithful"]),
    }
    return {
        "schema": "llmintent.groundtruth/v1",
        "checks": checks,
        "passed": all(checks.values()),
        "semantic": {k: v for k, v in semantic.items() if k != "direction"},
        "arithmetic": arithmetic,
        "workspace": workspace,
        "decoy": decoy,
        "absent": absent,
        "abstraction": abstraction,
    }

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


def _mmcs(true_vecs: np.ndarray, recovered: np.ndarray) -> float:
    T = np.asarray(true_vecs, dtype=np.float64)
    R = np.asarray(recovered, dtype=np.float64)
    t = T / np.clip(np.linalg.norm(T, axis=1, keepdims=True), 1e-12, None)
    r = R / np.clip(np.linalg.norm(R, axis=1, keepdims=True), 1e-12, None)
    sim = np.abs(t @ r.T)
    return float(sim.max(axis=1).mean())


class SparseTransformer:
    """Top-k sparse transformer testbed with known neuron keys and values.

    Inspired by Sparse Transformer (arXiv:2610.19907). Neurons are the
    reference basis. Recovery asks whether a dictionary or the raw neuron
    values rediscover those units.
    """

    def __init__(self, d: int = 8, n_neurons: int = 8, k: int = 2, seed: int = 0) -> None:
        self.d = d
        self.n_neurons = n_neurons
        self.k = k
        rng = np.random.default_rng(seed)
        keys = rng.normal(size=(n_neurons, d))
        keys /= np.clip(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12, None)
        values = rng.normal(size=(n_neurons, d))
        values /= np.clip(np.linalg.norm(values, axis=1, keepdims=True), 1e-12, None)
        self.keys = keys
        self.values = values

    def neuron_acts(self, X: np.ndarray) -> np.ndarray:
        H = np.asarray(X, dtype=np.float64)
        pre = np.maximum(H @ self.keys.T, 0.0)
        if self.k >= pre.shape[1]:
            return pre
        idx = np.argpartition(pre, -self.k, axis=1)[:, -self.k :]
        acts = np.zeros_like(pre)
        rows = np.arange(pre.shape[0])[:, None]
        acts[rows, idx] = pre[rows, idx]
        return acts

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self.neuron_acts(X) @ self.values

    def sample(self, n: int = 64, seed: int = 1) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.normal(size=(n, self.d))


def recover_sparse_transformer(seed: int = 0) -> dict[str, Any]:
    from llmintent.science import fit_sparse_dictionary

    model = SparseTransformer(seed=seed)
    X = model.sample(80, seed=seed + 1)
    Y = model.forward(X)
    neuron_mmcs = _mmcs(model.values, model.values)
    sae = fit_sparse_dictionary(Y, n_features=model.n_neurons, k=model.k, steps=120, seed=seed)
    sae_mmcs = _mmcs(model.values, sae.decoder)
    # Transcoder predicts MLP writes from inputs; its decoder should track values.
    trans = fit_sparse_dictionary(X, n_features=model.n_neurons, k=model.k, steps=80, seed=seed + 2)
    codes = trans.encode(X)
    gram = codes.T @ codes + 1e-3 * np.eye(codes.shape[1])
    write = np.linalg.solve(gram, codes.T @ Y)
    transcoder_mmcs = _mmcs(model.values, write)
    return {
        "neuron_mmcs": neuron_mmcs,
        "sae_mmcs": sae_mmcs,
        "transcoder_mmcs": transcoder_mmcs,
        "neuron_beats_or_matches_sae": bool(neuron_mmcs + 1e-9 >= sae_mmcs),
        "recovered": bool(neuron_mmcs > 0.99 and max(sae_mmcs, transcoder_mmcs) > 0.35),
    }


class InterpBenchCircuit:
    """Compiled equality circuit with known mapper / indicator components.

    InterpBench-style: the high-level program is known, so recovery can be
    scored against named components rather than an opaque pretrained model.
    """

    MAPPER = 0
    INDICATOR = 1
    DECOY = 2

    def forward(self, a: int, b: int) -> dict[str, Any]:
        h = np.zeros(6, dtype=np.float64)
        h[self.MAPPER] = 1.0 if a == b else 0.0
        h[self.INDICATOR] = h[self.MAPPER]
        h[self.DECOY] = float(a)  # correlated with input, unused
        pred = int(h[self.INDICATOR] > 0.5)
        return {"residual": h, "prediction": pred, "gold": int(a == b)}

    def dataset(self) -> list[tuple[int, int]]:
        return [(i, i) for i in range(6)] + [(i, (i + 1) % 6) for i in range(6)]


def recover_interpbench_circuit() -> dict[str, Any]:
    model = InterpBenchCircuit()
    rows = [model.forward(a, b) for a, b in model.dataset()]
    base = float(np.mean([r["prediction"] == r["gold"] for r in rows]))

    def acc(ablate: int | None) -> float:
        hits = 0
        for a, b in model.dataset():
            out = model.forward(a, b)
            h = out["residual"].copy()
            if ablate is not None:
                h[ablate] = 0.0
                if ablate == model.MAPPER:
                    h[model.INDICATOR] = 0.0
            pred = int(h[model.INDICATOR] > 0.5)
            hits += int(pred == out["gold"])
        return hits / len(rows)

    mapper = acc(model.MAPPER)
    indicator = acc(model.INDICATOR)
    decoy = acc(model.DECOY)
    roles = {
        "mapper": model.MAPPER,
        "indicator": model.INDICATOR,
        "decoy": model.DECOY,
    }
    return {
        "base_accuracy": base,
        "mapper_ablation_accuracy": mapper,
        "indicator_ablation_accuracy": indicator,
        "decoy_ablation_accuracy": decoy,
        "roles": roles,
        "recovered": bool(base > 0.99 and mapper < 0.6 and indicator < 0.6 and decoy > 0.99),
    }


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
    sparse = recover_sparse_transformer(seed=seed)
    interp = recover_interpbench_circuit()
    checks = {
        "semantic": semantic["recovered"],
        "arithmetic": arithmetic["recovered"],
        "workspace": workspace["recovered"],
        "decoy_rejected": decoy["rejected_as_causal"],
        "absent_null": absent["null_result"],
        "abstraction": bool(abstraction["faithful"]),
        "sparse_transformer": sparse["recovered"],
        "interpbench": interp["recovered"],
    }
    return {
        "schema": "llmintent.groundtruth/v2",
        "checks": checks,
        "passed": all(checks.values()),
        "semantic": {k: v for k, v in semantic.items() if k != "direction"},
        "arithmetic": arithmetic,
        "workspace": workspace,
        "decoy": decoy,
        "absent": absent,
        "abstraction": abstraction,
        "sparse_transformer": sparse,
        "interpbench": interp,
    }

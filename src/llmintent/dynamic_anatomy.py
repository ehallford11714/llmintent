"""Context-dependent functional anatomy.

Function = f(layer, token, context, task), not a fixed layer catalogue.
Prompt families are grouped by residual-mechanism similarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if nx < 1e-12 or ny < 1e-12:
        return 0.0
    return float(np.dot(x, y) / (nx * ny))


@dataclass
class DynamicAnatomyCell:
    layer: int
    token: int
    task: str
    context: str
    scores: dict[str, float]
    top_function: str


@dataclass
class DynamicAnatomyReport:
    cells: list[DynamicAnatomyCell]
    families: dict[str, list[int]]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cells": [
                {
                    "layer": c.layer,
                    "token": c.token,
                    "task": c.task,
                    "context": c.context,
                    "scores": c.scores,
                    "top_function": c.top_function,
                }
                for c in self.cells
            ],
            "families": self.families,
            "notes": list(self.notes),
        }


def score_dynamic_functions(
    residuals: np.ndarray,
    probes: dict[str, np.ndarray],
    *,
    task: str,
    context: str = "",
) -> list[DynamicAnatomyCell]:
    """Score each (layer, token) residual against named function probes.

    ``residuals`` shape: ``(n_layers, n_tokens, d)`` or ``(n_layers, d)``.
    Probe vectors are ``(d,)``.
    """
    H = np.asarray(residuals, dtype=np.float64)
    if H.ndim == 2:
        H = H[:, None, :]
    if H.ndim != 3:
        raise ValueError("residuals must be (layers, tokens, dim) or (layers, dim)")
    cells: list[DynamicAnatomyCell] = []
    for layer in range(H.shape[0]):
        for token in range(H.shape[1]):
            scores = {name: _cos(H[layer, token], vec) for name, vec in probes.items()}
            top = max(scores, key=scores.get) if scores else "unidentified"
            cells.append(
                DynamicAnatomyCell(
                    layer=layer,
                    token=token,
                    task=task,
                    context=context,
                    scores=scores,
                    top_function=top,
                )
            )
    return cells


def cluster_prompt_families(
    prompt_signatures: np.ndarray,
    *,
    threshold: float = 0.75,
) -> dict[str, list[int]]:
    """Greedy clustering of prompt-level mechanism signatures."""
    S = np.asarray(prompt_signatures, dtype=np.float64)
    if S.ndim == 1:
        S = S.reshape(1, -1)
    families: dict[str, list[int]] = {}
    assigned = [-1] * S.shape[0]
    fid = 0
    for i in range(S.shape[0]):
        if assigned[i] >= 0:
            continue
        name = f"family_{fid}"
        families[name] = [i]
        assigned[i] = fid
        for j in range(i + 1, S.shape[0]):
            if assigned[j] < 0 and _cos(S[i], S[j]) >= threshold:
                assigned[j] = fid
                families[name].append(j)
        fid += 1
    return families


def attention_mediated_circuit(
    attention: np.ndarray,
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return the strongest attention edges, averaged over heads if needed."""
    attn = np.asarray(attention, dtype=np.float64)
    if attn.ndim == 3:
        attn = attn.mean(axis=0)
    edges = []
    flat = [((int(t), int(s)), float(attn[t, s])) for t in range(attn.shape[0]) for s in range(attn.shape[1])]
    flat.sort(key=lambda kv: kv[1], reverse=True)
    for (tgt, src), w in flat[:top_k]:
        edges.append({"src": src, "tgt": tgt, "weight": w})
    return edges


def build_dynamic_anatomy(
    items: Sequence[dict[str, Any]],
    probes: dict[str, np.ndarray],
) -> DynamicAnatomyReport:
    """``items`` entries: residuals, task, optional context."""
    cells: list[DynamicAnatomyCell] = []
    signatures = []
    for item in items:
        item_cells = score_dynamic_functions(
            item["residuals"],
            probes,
            task=str(item.get("task", "")),
            context=str(item.get("context", "")),
        )
        cells.extend(item_cells)
        # Signature: concatenated top-function one-hots is unstable; use last-layer mean residual
        H = np.asarray(item["residuals"], dtype=np.float64)
        signatures.append(H.reshape(-1, H.shape[-1]).mean(axis=0))
    families = cluster_prompt_families(np.stack(signatures)) if signatures else {}
    return DynamicAnatomyReport(
        cells=cells,
        families=families,
        notes=[
            "A layer can change function across token, context, and task.",
            "Family clusters group prompts with similar residual signatures.",
        ],
    )

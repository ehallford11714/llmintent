"""Semantic interpretability of internal logits.

Internal logits are a readout of the residual through the unembedding, not a
claim that the model is already saying those tokens. This module turns a
layer x vocab logit stack into ranks, margins, family scores, and emergence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

SEMANTIC_FAMILIES: dict[str, tuple[str, ...]] = {
    "causal": ("because", "so", "if", "then", "therefore", "since"),
    "negation": ("not", "no", "never", "none", "without"),
    "question": ("who", "what", "why", "how", "when", "?"),
    "number": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    "sensory": ("see", "hear", "dark", "loud", "red", "shape", "song"),
    "action": ("go", "take", "open", "jump", "stop", "wait", "act"),
    "function": ("the", "a", "of", "to", "and", "in", "is"),
    "state": ("wet", "dry", "open", "closed", "hot", "cold"),
}


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(np.clip(x, -40.0, 40.0))
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)


def _entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, None)
    return -np.sum(p * np.log(p), axis=-1)


def classify_token(token: str) -> str:
    text = str(token).strip().lower()
    if not text:
        return "other"
    if re.fullmatch(r"[0-9]+", text):
        return "number"
    for family, cues in SEMANTIC_FAMILIES.items():
        if text in cues or any(text.startswith(c) and len(c) > 2 for c in cues):
            return family
    return "other"


@dataclass
class LayerLogitReadout:
    layer: int
    entropy: float
    top_tokens: list[str]
    top_probs: list[float]
    top_families: list[str]
    margin: float
    kl_to_final: float
    agrees_with_final: bool
    family_mass: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "entropy": round(self.entropy, 4),
            "top_tokens": list(self.top_tokens),
            "top_probs": [round(p, 4) for p in self.top_probs],
            "top_families": list(self.top_families),
            "margin": round(self.margin, 4),
            "kl_to_final": round(self.kl_to_final, 4),
            "agrees_with_final": self.agrees_with_final,
            "family_mass": {k: round(v, 4) for k, v in self.family_mass.items()},
        }


@dataclass
class InternalLogitReport:
    tokens: list[str]
    layers: list[LayerLogitReadout]
    tracked_ranks: dict[str, list[int]]
    emergence: dict[str, int | None]
    final_token: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_token": self.final_token,
            "layers": [row.to_dict() for row in self.layers],
            "tracked_ranks": self.tracked_ranks,
            "emergence": self.emergence,
            "notes": list(self.notes),
        }


def interpret_logit_stack(
    logits: np.ndarray,
    vocab: Sequence[str],
    *,
    top_k: int = 5,
    track: Sequence[str] | None = None,
    hold: int = 2,
) -> InternalLogitReport:
    """Interpret a ``(n_layers, vocab)`` internal-logit stack."""
    L = np.asarray(logits, dtype=np.float64)
    if L.ndim != 2:
        raise ValueError("logits must be (n_layers, vocab)")
    names = [str(t) for t in vocab]
    if L.shape[1] != len(names):
        raise ValueError("vocab length must match logit width")
    probs = _softmax(L)
    final = probs[-1]
    final_id = int(np.argmax(final))
    families = [classify_token(t) for t in names]
    family_names = list(SEMANTIC_FAMILIES) + ["other"]
    rows: list[LayerLogitReadout] = []
    for layer in range(L.shape[0]):
        p = probs[layer]
        order = np.argsort(-p)[:top_k]
        top_tokens = [names[i] for i in order]
        top_probs = [float(p[i]) for i in order]
        top_families = [families[i] for i in order]
        margin = float(top_probs[0] - top_probs[1]) if len(top_probs) > 1 else float(top_probs[0])
        kl = float(np.sum(final * (np.log(np.clip(final, 1e-12, None)) - np.log(np.clip(p, 1e-12, None)))))
        mass = {fam: 0.0 for fam in family_names}
        for i, fam in enumerate(families):
            mass[fam] += float(p[i])
        rows.append(
            LayerLogitReadout(
                layer=layer,
                entropy=float(_entropy(p[None, :])[0]),
                top_tokens=top_tokens,
                top_probs=top_probs,
                top_families=top_families,
                margin=margin,
                kl_to_final=kl,
                agrees_with_final=int(order[0]) == final_id,
                family_mass=mass,
            )
        )

    tracked = list(track) if track is not None else [names[final_id]]
    name_to_id = {n: i for i, n in enumerate(names)}
    ranks: dict[str, list[int]] = {}
    emergence: dict[str, int | None] = {}
    for tok in tracked:
        tid = name_to_id.get(tok)
        if tid is None:
            ranks[tok] = []
            emergence[tok] = None
            continue
        tok_ranks = [int((probs[layer] > probs[layer, tid]).sum() + 1) for layer in range(L.shape[0])]
        ranks[tok] = tok_ranks
        found = None
        for i, rank in enumerate(tok_ranks):
            window = tok_ranks[i : i + hold]
            if len(window) == hold and all(r <= top_k for r in window):
                found = i
                break
        emergence[tok] = found

    return InternalLogitReport(
        tokens=names,
        layers=rows,
        tracked_ranks=ranks,
        emergence=emergence,
        final_token=names[final_id],
        notes=[
            "Internal logits are an unembedding readout, not the model's verbalized thought.",
            "Family labels are lexical cues over decoded tokens.",
            "Emergence is the first layer where a tracked token stays in the top-k.",
        ],
    )


def demo_logit_stack(n_layers: int = 8) -> tuple[np.ndarray, list[str]]:
    """Synthetic stack: sensory tokens early, causal tokens mid, answer late."""
    vocab = [
        "the",
        "dark",
        "shape",
        "because",
        "if",
        "wait",
        "open",
        "wet",
        "Paris",
        "7",
    ]
    V = len(vocab)
    logits = np.full((n_layers, V), -2.0, dtype=np.float64)
    for layer in range(n_layers):
        depth = layer / max(n_layers - 1, 1)
        logits[layer, 0] = 1.2 - depth  # the
        logits[layer, 1] = 1.6 * (1.0 - depth)  # dark
        logits[layer, 2] = 1.3 * (1.0 - depth)  # shape
        logits[layer, 3] = 0.4 + 1.4 * np.sin(np.pi * depth)  # because
        logits[layer, 4] = 0.2 + 1.1 * np.sin(np.pi * depth)  # if
        logits[layer, 5] = 0.3 + 0.8 * depth  # wait
        logits[layer, 7] = -0.5 + 2.4 * depth  # wet
        logits[layer, 8] = -1.0 + 0.4 * depth  # Paris
        logits[layer, 9] = -0.8 + 0.3 * depth  # 7
    return logits, vocab


def run_internal_logit_demo() -> dict[str, Any]:
    logits, vocab = demo_logit_stack()
    report = interpret_logit_stack(logits, vocab, track=["wet", "because", "dark"])
    return {
        "schema": "llmintent.internal_logits/v1",
        "passed": report.emergence.get("wet") is not None and report.final_token == "wet",
        "report": report.to_dict(),
        "logits_shape": list(logits.shape),
    }


def interpret_bundle_logits(bundle: Any, prompt: str, *, top_k: int = 5, track: Sequence[str] | None = None) -> InternalLogitReport:
    """Run a model forward and interpret last-token logits at every layer."""
    from llmintent.forward import forward_hidden_states, get_lm_head, normalize_hidden
    import torch
    import torch.nn.functional as F

    _, states = forward_hidden_states(bundle, prompt)
    head = get_lm_head(bundle)
    weight = head.weight.detach().float()
    rows = []
    for st in states:
        hidden = st[0, -1]
        normed = normalize_hidden(bundle, hidden)
        logits = F.linear(normed.float(), weight.to(normed.device))
        rows.append(logits.detach().float().cpu().numpy())
    stack = np.stack(rows, axis=0)
    vocab = [bundle.tokenizer.decode([i]) for i in range(stack.shape[1])]
    # Decoding a full 100k+ vocab for the report is expensive; keep ids as tokens
    # only for the union of per-layer top-k plus tracked strings.
    report = interpret_logit_stack(stack, [str(i) for i in range(stack.shape[1])], top_k=top_k, track=None)
    # Relabel top tokens with decoded strings.
    for layer, readout in enumerate(report.layers):
        decoded = [bundle.tokenizer.decode([int(tok)]).strip() or tok for tok in readout.top_tokens]
        readout.top_tokens = decoded
        readout.top_families = [classify_token(t) for t in decoded]
    if track:
        # Recompute tracked ranks with decoded vocab is unnecessary; track by encoded ids.
        tracked_ranks = {}
        emergence = {}
        probs = _softmax(stack)
        for tok in track:
            ids = bundle.tokenizer.encode(tok, add_special_tokens=False)
            if not ids:
                tracked_ranks[tok] = []
                emergence[tok] = None
                continue
            tid = int(ids[0])
            ranks = [int((probs[layer] > probs[layer, tid]).sum() + 1) for layer in range(stack.shape[0])]
            tracked_ranks[tok] = ranks
            found = None
            for i, rank in enumerate(ranks):
                window = ranks[i : i + 2]
                if len(window) == 2 and all(r <= top_k for r in window):
                    found = i
                    break
            emergence[tok] = found
        report.tracked_ranks = tracked_ranks
        report.emergence = emergence
    report.final_token = bundle.tokenizer.decode([int(np.argmax(stack[-1]))]).strip()
    report.tokens = []
    return report

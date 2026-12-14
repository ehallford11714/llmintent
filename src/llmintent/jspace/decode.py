"""Decode hidden states into ranked verbal intents (logit lens, J-lens & Centered J++ lens)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from llmintent.forward import normalize_hidden
from llmintent.models import ModelBundle


@dataclass(frozen=True)
class IntentToken:
    token_id: int
    token: str
    probability: float
    logit: float
    rank: int


def logit_lens_decode(
    bundle: ModelBundle,
    hidden: torch.Tensor,
    *,
    top_k: int = 10,
) -> list[IntentToken]:
    """
    Standard logit lens: project normalized hidden state through unembedding.

    Equivalent to J-lens with J = I (Anthropic paper baseline).
    """
    from llmintent.models import get_unembedding_matrix

    unembed = get_unembedding_matrix(bundle.model)
    normed = normalize_hidden(bundle, hidden)
    logits = F.linear(normed, unembed)
    return _top_intents(bundle, logits, top_k)


def decode_intents(
    bundle: ModelBundle,
    hidden: torch.Tensor,
    *,
    layer: int,
    transport: torch.Tensor | None = None,
    top_k: int = 10,
) -> list[IntentToken]:
    """
    J-lens decode: softmax(W_U @ norm(J_l @ h_l)).

    When transport is None, falls back to logit lens (identity transport).
    """
    from llmintent.models import get_unembedding_matrix

    unembed = get_unembedding_matrix(bundle.model)
    h = hidden.float()
    if transport is not None:
        h = h @ transport.to(h.device).T
    normed = normalize_hidden(bundle, h)
    logits = F.linear(normed, unembed)
    return _top_intents(bundle, logits, top_k)


def centered_j_decode_from_arrays(
    hidden: np.ndarray | torch.Tensor,
    unembed: np.ndarray | torch.Tensor,
    *,
    transport: np.ndarray | torch.Tensor | None = None,
    residual_mean: np.ndarray | torch.Tensor | None = None,
    unembed_mean: np.ndarray | torch.Tensor | None = None,
    top_k: int = 10,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Centered J-Lens cosine overlap decoding (Fields Institute / LessWrong, Nov–Dec 2026).

    1. Center residual: ``h_c = h - h_bar_l``
    2. Center unembedding rows: ``W_c = W_U - W_U_bar``
    3. Compute centered J-lens vectors ``V = W_c @ J_l`` (so ``h_c @ V.T = (h_c @ J_l.T) @ W_c.T``)
       with per-token L2 normalization of each row of ``V``.
    4. Rank cosine overlaps ``cos(h_c, v_i)`` and return ``(top_indices, top_overlaps, occupancy)``.

    ``occupancy`` is the centered J-space occupancy: fraction of positive top-k
    overlap energy relative to the maximum possible unit overlap.
    """
    h = np.asarray(hidden.detach().cpu().numpy() if isinstance(hidden, torch.Tensor) else hidden, dtype=np.float64).reshape(-1)
    w = np.asarray(unembed.detach().cpu().numpy() if isinstance(unembed, torch.Tensor) else unembed, dtype=np.float64)
    if residual_mean is not None:
        hm = np.asarray(
            residual_mean.detach().cpu().numpy() if isinstance(residual_mean, torch.Tensor) else residual_mean,
            dtype=np.float64,
        ).reshape(-1)
        h = h - hm

    if unembed_mean is not None:
        wm = np.asarray(
            unembed_mean.detach().cpu().numpy() if isinstance(unembed_mean, torch.Tensor) else unembed_mean,
            dtype=np.float64,
        ).reshape(1, -1)
    else:
        wm = w.mean(axis=0, keepdims=True)
    w_c = w - wm  # [vocab, d_out]

    if transport is not None:
        j = np.asarray(
            transport.detach().cpu().numpy() if isinstance(transport, torch.Tensor) else transport,
            dtype=np.float64,
        )
        # V rows are J_l^T (w_v - w_bar); since h_proj = h @ J.T = J @ h,
        # <J @ h, w_c_v> = <h, J.T @ w_c_v>, so row v of V is w_c_v @ J.
        v_mat = w_c @ j  # [vocab, d_in]
    else:
        v_mat = w_c

    h_norm = float(np.linalg.norm(h))
    if h_norm < 1e-12:
        k = min(top_k, w.shape[0])
        return np.arange(k, dtype=np.int64), np.zeros(k, dtype=np.float64), 0.0

    v_norms = np.linalg.norm(v_mat, axis=1)
    valid = v_norms > 1e-12
    overlaps = np.zeros(w.shape[0], dtype=np.float64)
    overlaps[valid] = (v_mat[valid] @ h) / (v_norms[valid] * h_norm)

    k = min(int(top_k), int(w.shape[0]))
    top_idx = np.argsort(-overlaps)[:k]
    top_vals = overlaps[top_idx]
    pos_vals = np.clip(top_vals, 0.0, 1.0)
    occupancy = float(np.sqrt(np.mean(pos_vals**2))) if pos_vals.size else 0.0
    return top_idx, top_vals, occupancy


def centered_j_decode(
    bundle: ModelBundle,
    hidden: torch.Tensor,
    *,
    layer: int,
    transport: torch.Tensor | None = None,
    residual_mean: torch.Tensor | None = None,
    top_k: int = 10,
    temperature: float = 0.1,
) -> list[IntentToken]:
    """Decode a ``ModelBundle`` residual via Centered J-Lens cosine overlaps.

    ``IntentToken.logit`` stores the centered cosine overlap in ``[-1, 1]``;
    ``IntentToken.probability`` stores the softmax over top-k overlaps.
    """
    from llmintent.models import get_unembedding_matrix

    unembed = get_unembedding_matrix(bundle.model).detach().float()
    top_idx, top_vals, _ = centered_j_decode_from_arrays(
        hidden.detach().float(),
        unembed,
        transport=transport,
        residual_mean=residual_mean,
        top_k=top_k,
    )
    t = max(float(temperature), 1e-4)
    scaled = (top_vals - np.max(top_vals)) / t if top_vals.size else top_vals
    probs = np.exp(np.clip(scaled, -40.0, 40.0))
    probs = probs / max(float(probs.sum()), 1e-12)
    return [
        IntentToken(
            token_id=int(tid),
            token=bundle.tokenizer.decode([int(tid)]).strip(),
            probability=float(p),
            logit=float(ov),
            rank=i + 1,
        )
        for i, (tid, ov, p) in enumerate(zip(top_idx, top_vals, probs))
    ]


def centered_jspace_occupancy(
    bundle: ModelBundle,
    hidden: torch.Tensor,
    *,
    transport: torch.Tensor | None = None,
    residual_mean: torch.Tensor | None = None,
    top_k: int = 10,
) -> float:
    """Scalar Centered J-Space occupancy at a single layer."""
    from llmintent.models import get_unembedding_matrix

    unembed = get_unembedding_matrix(bundle.model).detach().float()
    _, _, occ = centered_j_decode_from_arrays(
        hidden.detach().float(),
        unembed,
        transport=transport,
        residual_mean=residual_mean,
        top_k=top_k,
    )
    return occ


def probe_concept(
    bundle: ModelBundle,
    hidden: torch.Tensor,
    token: str,
    *,
    transport: torch.Tensor | None = None,
) -> float:
    """Workspace loading score for a single concept (inner product in logit space)."""
    from llmintent.models import get_unembedding_matrix

    token_ids = bundle.tokenizer.encode(token, add_special_tokens=False)
    if not token_ids:
        return 0.0
    token_id = token_ids[0]
    unembed = get_unembedding_matrix(bundle.model)
    h = hidden.float()
    if transport is not None:
        h = h @ transport.to(h.device).T
    normed = normalize_hidden(bundle, h)
    logits = F.linear(normed, unembed)
    return float(logits[token_id].item())


def _top_intents(bundle: ModelBundle, logits: torch.Tensor, top_k: int) -> list[IntentToken]:
    probs = F.softmax(logits, dim=-1)
    k = min(top_k, logits.shape[-1])
    top_probs, top_ids = torch.topk(probs, k)
    top_logits = logits[top_ids]
    return [
        IntentToken(
            token_id=int(tid),
            token=bundle.tokenizer.decode([int(tid)]).strip(),
            probability=float(prob.detach().item()),
            logit=float(log.detach().item()),
            rank=i + 1,
        )
        for i, (prob, log, tid) in enumerate(zip(top_probs, top_logits, top_ids))
    ]

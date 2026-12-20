"""Fine-grained attention sites on a reference eager path."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

ATTENTION_SITES = (
    "q",
    "k",
    "v",
    "scores",
    "pattern",
    "head_output",
    "mask",
)


class EagerAttention(nn.Module):
    """Reference attention path used when fused kernels hide Q/K/V."""

    def __init__(self, width: int = 8, n_heads: int = 2):
        super().__init__()
        self.width = width
        self.n_heads = n_heads
        self.head_dim = width // n_heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        b, t, _ = q.shape
        qh = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        kh = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        vh = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = qh @ kh.transpose(-1, -2) / max(self.head_dim ** 0.5, 1e-6)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        pattern = torch.softmax(scores, dim=-1)
        head = pattern @ vh
        merged = head.transpose(1, 2).contiguous().view(b, t, self.width)
        return {
            "q": q,
            "k": k,
            "v": v,
            "scores": scores,
            "pattern": pattern,
            "head_output": head,
            "output": self.out(merged),
            "mask": mask if mask is not None else torch.ones(b, 1, t, t, device=x.device),
        }


def capture_attention(module: EagerAttention, x: torch.Tensor, sites: list[str] | None = None) -> dict[str, Any]:
    module.eval()
    with torch.no_grad():
        out = module(x)
    wanted = sites or list(ATTENTION_SITES)
    captured = {}
    for site in wanted:
        if site not in out:
            captured[site] = {"available": False, "reason": f"{site} is not produced by this path"}
        else:
            captured[site] = {"available": True, "shape": list(out[site].shape)}
    return {"path": "eager_reference", "sites": captured, "fused": False}


def decompose_qk_ov(module: EagerAttention) -> dict[str, Any]:
    wq = module.q_proj.weight.detach().cpu().numpy()
    wk = module.k_proj.weight.detach().cpu().numpy()
    wv = module.v_proj.weight.detach().cpu().numpy()
    wo = module.out.weight.detach().cpu().numpy()
    qk = wq.T @ wk
    ov = wv.T @ wo
    return {
        "qk_frobenius": float(np.linalg.norm(qk)),
        "ov_frobenius": float(np.linalg.norm(ov)),
        "n_heads": module.n_heads,
        "approximation": False,
    }

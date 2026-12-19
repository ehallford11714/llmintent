"""SVD decomposition of FFN weights (notebook perform_svd_on_ffn)."""

from __future__ import annotations

import torch


def perform_svd_on_ffn(weight_matrix: torch.Tensor, top_k: int = 50) -> torch.Tensor:
    """
    Decompose FFN weights and return top hidden-dimension components.

    Returns shape [hidden_dim, top_k].
    """
    w = weight_matrix.detach().to(torch.float32)
    if w.shape[0] < w.shape[1]:
        w = w.t()
    # Large FFN blocks (Glimmer 19968×6656) are slow on CPU; use CUDA when free.
    out_device = w.device
    if torch.cuda.is_available() and w.device.type == "cpu" and w.numel() >= 1_000_000:
        try:
            w = w.cuda()
        except RuntimeError:
            w = w.cpu()
    _, _, vh = torch.linalg.svd(w, full_matrices=False)
    top = vh[:top_k, :].t()
    return top.to(out_device)


def top_projected_components(
    weight_matrix: torch.Tensor,
    projection: torch.Tensor,
    top_k: int = 50,
) -> torch.Tensor:
    """SVD components projected into GloVe space. Shape [top_k, glove_dim]."""
    top_v = perform_svd_on_ffn(weight_matrix, top_k=top_k)
    return top_v.t() @ projection

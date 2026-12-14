"""Retracement blocks: focus gate and retrace merge."""

from __future__ import annotations

import torch
import torch.nn as nn


class FocusGate(nn.Module):
    """
    Gated injection of a focus direction into hidden states.

    h' = h + coeff * sigmoid(cos(h, v) / temperature) * v

    Implements concentration of computation along a reasoning axis without
    retraining base transformer weights.
    """

    def __init__(self, hidden_size: int, coefficient: float = 0.35, temperature: float = 1.0):
        super().__init__()
        self.coefficient = coefficient
        self.temperature = temperature
        self.register_buffer("focus_vector", torch.zeros(hidden_size))

    def set_focus_vector(self, vec: torch.Tensor) -> None:
        vec = vec.float().detach()
        vec = vec / (torch.norm(vec) + 1e-8)
        self.focus_vector.copy_(vec.to(self.focus_vector.device))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        v = self.focus_vector.to(hidden.dtype)
        h = hidden
        # Cosine-like gate per token position
        h_norm = torch.norm(h, dim=-1, keepdim=True).clamp(min=1e-8)
        v_exp = v.view(1, 1, -1)
        cos = (h * v_exp).sum(dim=-1, keepdim=True) / h_norm
        gate = torch.sigmoid(cos / self.temperature)
        return h + self.coefficient * gate * v_exp


class RetraceMerge(nn.Module):
    """
    Blend current hidden state with a retrace snapshot.

    h' = (1 - blend) * h + blend * h_retrace

    Used in dual-pass / workspace-loop modes.
    """

    def __init__(self, blend: float = 0.4):
        super().__init__()
        self.blend = blend
        self.register_buffer("retrace_snapshot", torch.zeros(1))

    def set_snapshot(self, hidden: torch.Tensor) -> None:
        self.retrace_snapshot = hidden.detach().clone()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        snap = self.retrace_snapshot.to(hidden.dtype)
        if snap.shape != hidden.shape:
            return hidden
        return (1.0 - self.blend) * hidden + self.blend * snap


def compute_self_focus_vector(hidden: torch.Tensor) -> torch.Tensor:
    """
    Derive focus direction from hidden states at pivot (self-retrace signal).

    Uses mean hidden state contrasted with layer dispersion direction.
    """
    # hidden: [batch, seq, dim]
    mean_h = hidden.mean(dim=1)  # [batch, dim]
    centered = hidden - mean_h.unsqueeze(1)
    dispersion = centered.mean(dim=1)
    focus = mean_h - 0.5 * dispersion
    focus = focus.mean(dim=0)
    return focus / (torch.norm(focus) + 1e-8)


class ActivationCapGate(nn.Module):
    """Dynamic activation capping along a unit concept/risk direction.

    Reference: "Mitigating Reward Hacking in Realistic Scenarios through
    Representation Engineering" (arXiv:2610.29129, Oct 2026).

    Unlike unconditional additive steering, activation capping perturbs a hidden
    state *only* when its projection ``p = <h, u>`` violates ``cap``:
    - ``mode="upper"`` (suppress undesirable direction): if ``p > cap``,
      replaces ``h <- h - (p - cap) * u`` so ``<h', u> == cap``.
    - ``mode="lower"`` (floor desirable direction): if ``p < cap``,
      replaces ``h <- h + (cap - p) * u`` so ``<h', u> == cap``.
    Activations already within safe bounds are strictly unchanged (zero side effect).
    """

    def __init__(self, hidden_size: int, cap: float = 0.0, mode: str = "upper"):
        super().__init__()
        if mode not in ("upper", "lower"):
            raise ValueError(f"mode must be 'upper' or 'lower', got {mode!r}")
        self.cap = float(cap)
        self.mode = mode
        self.register_buffer("direction", torch.zeros(hidden_size))

    def set_direction(self, vec: torch.Tensor) -> None:
        v = vec.float().detach().reshape(-1)
        v = v / (torch.norm(v) + 1e-8)
        self.direction.copy_(v.to(self.direction.device))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        u = self.direction.to(device=hidden.device, dtype=hidden.dtype)
        u_norm = torch.norm(u)
        if float(u_norm.item()) < 1e-8:
            return hidden
        u = u / u_norm
        proj = (hidden * u).sum(dim=-1, keepdim=True)
        if self.mode == "upper":
            excess = torch.clamp(proj - self.cap, min=0.0)
            return hidden - excess * u
        deficit = torch.clamp(self.cap - proj, min=0.0)
        return hidden + deficit * u


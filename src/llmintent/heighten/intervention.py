"""Activation-level focus steering at reasoning layers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from llmintent.cognitive.types import CognitiveModuleProfile
from llmintent.forward import forward_hidden_states, get_lm_head, normalize_hidden
from llmintent.heighten.focus import compare_focus, compute_focus_metrics
from llmintent.heighten.types import FocusMetrics
from llmintent.kernels.kl_kernel import collect_twin_hidden_matrix
from llmintent.models import ModelBundle, get_transformer_layers
from llmintent.trajectory import build_trajectory_mapping


@dataclass
class SteeringResult:
    baseline_focus: FocusMetrics
    steered_focus: FocusMetrics
    focus_gain: dict[str, float]
    layers_steered: list[int]
    coefficient: float

    def to_dict(self) -> dict:
        return {
            "baseline_focus": self.baseline_focus.to_dict(),
            "steered_focus": self.steered_focus.to_dict(),
            "focus_gain": compare_focus(self.baseline_focus, self.steered_focus),
            "layers_steered": self.layers_steered,
            "coefficient": self.coefficient,
        }


def extract_reasoning_focus_vector(
    bundle: ModelBundle,
    anchor_prompt: str,
    retrace_prompt: str,
    *,
    cognitive: CognitiveModuleProfile | None = None,
    position: int = -1,
) -> torch.Tensor:
    """
    Direction in hidden space from diffuse → focused reasoning.

    Uses twin hidden delta (retrace − anchor), optionally scaled by reasoning kernel.
    """
    h_a, h_b = collect_twin_hidden_matrix(bundle, anchor_prompt, retrace_prompt, position=position)
    delta = (h_b - h_a).mean(dim=0)
    vec = delta / (torch.norm(delta) + 1e-8)

    if cognitive is not None:
        reasoning_kernel = next((k for k in cognitive.kernels if k.module == "reasoning"), None)
        if reasoning_kernel is not None and reasoning_kernel.kernel_basis.numel() > 0:
            basis = reasoning_kernel.kernel_basis[0].float()
            basis = basis / (torch.norm(basis) + 1e-8)
            vec = 0.6 * vec + 0.4 * basis
            vec = vec / (torch.norm(vec) + 1e-8)

    return vec


@contextmanager
def steering_hooks(
    bundle: ModelBundle,
    layer_indices: list[int],
    steering_vector: torch.Tensor,
    coefficient: float,
):
    """Register forward hooks that add steering_vector to the last token hidden state."""
    layers = get_transformer_layers(bundle.model)
    handles: list[torch.utils.hooks.RemovableHandle] = []
    vec = steering_vector.float()

    def _make_hook():
        def hook(_module, _inp, out):
            if isinstance(out, tuple):
                hidden = out[0]
                hidden = hidden.clone()
                hidden[:, -1, :] = hidden[:, -1, :] + coefficient * vec.to(hidden.device)
                return (hidden,) + out[1:]
            hidden = out.clone()
            hidden[:, -1, :] = hidden[:, -1, :] + coefficient * vec.to(hidden.device)
            return hidden

        return hook

    for idx in layer_indices:
        idx = max(0, min(idx, len(layers) - 1))
        handles.append(layers[idx].register_forward_hook(_make_hook()))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


# Backward-compatible alias
_steering_hooks = steering_hooks


def forward_with_focus_steering(
    bundle: ModelBundle,
    text: str,
    layer_indices: list[int],
    steering_vector: torch.Tensor,
    *,
    coefficient: float = 0.5,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """
    Forward pass with reasoning focus vector injected at selected layers.

    Returns (hidden_states, final_logits_at_last_token).
    """
    with steering_hooks(bundle, layer_indices, steering_vector, coefficient):
        _, states = forward_hidden_states(bundle, text)
    head = get_lm_head(bundle)
    last = normalize_hidden(bundle, states[-1][0, -1, :].float())
    logits = head(last.to(bundle.device))
    return states, logits


def apply_focus_steering(
    bundle: ModelBundle,
    prompt: str,
    anchor_prompt: str,
    retrace_prompt: str,
    *,
    layer_indices: list[int],
    concepts: list[str] | None = None,
    coefficient: float = 0.5,
    transport=None,
    cognitive: CognitiveModuleProfile | None = None,
) -> SteeringResult:
    """
    Measure focus gain from activation steering toward retrace direction.

    Compares trajectory focus before/after steering at reasoning layers.
    """
    baseline_mapping = build_trajectory_mapping(
        bundle,
        prompt,
        twin_b=anchor_prompt,
        transport=transport,
        concepts=concepts,
    )
    baseline_focus = compute_focus_metrics(baseline_mapping)

    vec = extract_reasoning_focus_vector(
        bundle,
        anchor_prompt,
        retrace_prompt,
        cognitive=cognitive,
        position=-1,
    )

    with steering_hooks(bundle, layer_indices, vec, coefficient):
        steered_mapping = build_trajectory_mapping(
            bundle,
            prompt,
            twin_b=retrace_prompt,
            transport=transport,
            concepts=concepts,
        )
    steered_focus = compute_focus_metrics(steered_mapping)

    return SteeringResult(
        baseline_focus=baseline_focus,
        steered_focus=steered_focus,
        focus_gain=compare_focus(baseline_focus, steered_focus),
        layers_steered=layer_indices,
        coefficient=coefficient,
    )


def cap_hidden_projection(
    hidden: torch.Tensor,
    direction: torch.Tensor,
    cap: float,
    *,
    mode: str = "upper",
    all_positions: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Clamp hidden-state projection along ``direction`` (arXiv:2610.29129).

    Returns ``(new_hidden, modified)``. Leaves tensors strictly untouched when
    within bounds.
    """
    u = direction.to(device=hidden.device, dtype=hidden.dtype).reshape(-1)
    u = u / (torch.norm(u) + 1e-8)
    out = hidden.clone()
    slc = out if all_positions else out[:, -1:, :]
    proj = (slc * u).sum(dim=-1, keepdim=True)
    if mode == "upper":
        delta = torch.clamp(proj - float(cap), min=0.0)
        modified = bool((delta > 0).any().item())
        if modified:
            if all_positions:
                out = out - delta * u
            else:
                out[:, -1:, :] = slc - delta * u
    elif mode == "lower":
        delta = torch.clamp(float(cap) - proj, min=0.0)
        modified = bool((delta > 0).any().item())
        if modified:
            if all_positions:
                out = out + delta * u
            else:
                out[:, -1:, :] = slc + delta * u
    else:
        raise ValueError(f"mode must be 'upper' or 'lower', got {mode!r}")
    return out, modified


@contextmanager
def activation_capping_hooks(
    bundle: ModelBundle,
    layer_indices: list[int],
    direction: torch.Tensor,
    cap: float,
    *,
    mode: str = "upper",
    all_positions: bool = False,
    stats: dict[str, int] | None = None,
):
    """Forward hooks applying dynamic activation capping (arXiv:2610.29129)."""
    layers = get_transformer_layers(bundle.model)
    handles: list[torch.utils.hooks.RemovableHandle] = []
    vec = direction.float().detach()
    if stats is not None:
        stats.setdefault("calls", 0)
        stats.setdefault("capped", 0)

    def _make_hook():
        def hook(_module, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            new_h, modified = cap_hidden_projection(
                hidden, vec, cap, mode=mode, all_positions=all_positions
            )
            if stats is not None:
                stats["calls"] += 1
                if modified:
                    stats["capped"] += 1
            return ((new_h,) + out[1:]) if isinstance(out, tuple) else new_h

        return hook

    for idx in layer_indices:
        idx = max(0, min(idx, len(layers) - 1))
        handles.append(layers[idx].register_forward_hook(_make_hook()))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def probe_gated_steering_hooks(
    bundle: ModelBundle,
    layer_indices: list[int],
    read_direction: torch.Tensor,
    write_direction: torch.Tensor,
    *,
    threshold: float,
    coefficient: float,
    scale_by_norm: bool = False,
    stats: dict[str, int] | None = None,
):
    """Probe with ``read_direction``; steer with ``write_direction`` iff score >= threshold.

    Implements the H2c probe-then-steer dissociation from arXiv:2611.19499 (Nov 2026).
    """
    layers = get_transformer_layers(bundle.model)
    handles: list[torch.utils.hooks.RemovableHandle] = []
    r_vec = read_direction.float().detach().reshape(-1)
    r_vec = r_vec / (torch.norm(r_vec) + 1e-8)
    w_vec = write_direction.float().detach().reshape(-1)
    w_vec = w_vec / (torch.norm(w_vec) + 1e-8)
    if stats is not None:
        stats.setdefault("calls", 0)
        stats.setdefault("triggered", 0)

    def _make_hook():
        def hook(_module, _inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            last = hidden[:, -1, :].float()
            r = r_vec.to(last.device)
            scores = (last * r).sum(dim=-1)
            mask = scores >= float(threshold)
            if stats is not None:
                stats["calls"] += 1
                if bool(mask.any().item()):
                    stats["triggered"] += 1
            if not bool(mask.any().item()):
                return out
            new_h = hidden.clone()
            w = w_vec.to(device=hidden.device, dtype=hidden.dtype)
            if scale_by_norm:
                step = coefficient * torch.norm(new_h[:, -1, :], dim=-1, keepdim=True)
            else:
                step = torch.full((new_h.shape[0], 1), float(coefficient), device=hidden.device, dtype=hidden.dtype)
            m = mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
            new_h[:, -1, :] = new_h[:, -1, :] + m * step * w
            return ((new_h,) + out[1:]) if isinstance(out, tuple) else new_h

        return hook

    for idx in layer_indices:
        idx = max(0, min(idx, len(layers) - 1))
        handles.append(layers[idx].register_forward_hook(_make_hook()))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@dataclass
class ReactInterventionConfig:
    """Configuration for REACT early-CoT single-shot activation control (arXiv:2610.32113)."""

    layer_index: int
    safety_direction: torch.Tensor
    coefficient: float = 1.0
    cot_window: tuple[int, int] = (1, 5)  # 1-indexed opening CoT steps (t_1..t_5)
    risk_direction: torch.Tensor | None = None
    risk_threshold: float = 0.0
    max_edits: int = 1


@contextmanager
def react_early_cot_hooks(
    bundle: ModelBundle,
    config: ReactInterventionConfig,
    *,
    state: dict[str, int] | None = None,
):
    """Apply a single conditional safety edit inside opening CoT steps ``t_1..t_5``.

    Each forward call increments ``state["step"]`` (starting at 1). Once an edit
    fires (and ``edits_applied >= max_edits``), all subsequent tokens generate
    unmodified — matching REACT's single-shot early-CoT protocol (arXiv:2610.32113).
    """
    layers = get_transformer_layers(bundle.model)
    idx = max(0, min(int(config.layer_index), len(layers) - 1))
    s_vec = config.safety_direction.float().detach().reshape(-1)
    s_vec = s_vec / (torch.norm(s_vec) + 1e-8)
    r_vec = (
        config.risk_direction.float().detach().reshape(-1)
        if config.risk_direction is not None
        else None
    )
    if r_vec is not None:
        r_vec = r_vec / (torch.norm(r_vec) + 1e-8)

    tracker = state if state is not None else {}
    tracker.setdefault("step", 0)
    tracker.setdefault("edits_applied", 0)
    tracker.setdefault("edited_step", -1)
    lo, hi = int(config.cot_window[0]), int(config.cot_window[1])

    def hook(_module, _inp, out):
        tracker["step"] += 1
        step = tracker["step"]
        if tracker["edits_applied"] >= int(config.max_edits):
            return out
        if step < lo or step > hi:
            return out
        hidden = out[0] if isinstance(out, tuple) else out
        if r_vec is not None:
            last = hidden[:, -1, :].float()
            score = float((last * r_vec.to(last.device)).sum(dim=-1).mean().item())
            if score < float(config.risk_threshold):
                return out
        new_h = hidden.clone()
        s = s_vec.to(device=hidden.device, dtype=hidden.dtype)
        new_h[:, -1, :] = new_h[:, -1, :] + float(config.coefficient) * s
        tracker["edits_applied"] += 1
        tracker["edited_step"] = step
        return ((new_h,) + out[1:]) if isinstance(out, tuple) else new_h

    handle = layers[idx].register_forward_hook(hook)
    try:
        yield tracker
    finally:
        handle.remove()


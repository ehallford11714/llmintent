"""Fit layer transport maps J_l approximating h_final ≈ J_l @ h_l (Jacobian lens & J++ lens).

References:
- Gurnee et al., "Verbalizable Representations Form a Global Workspace in Language Models" (2026)
- Ayonrinde & Lindsey, "The J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses" (Oct 2026)
- Fields Institute AI Safety, "The Centered J-Lens" (Nov/Dec 2026)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from llmintent.forward import forward_hidden_states
from llmintent.models import ModelBundle


@dataclass
class TransportMaps:
    """Per-layer linear transport matrices toward the final residual basis."""

    maps: dict[int, torch.Tensor]
    num_layers: int
    num_samples: int

    def get(self, layer: int) -> torch.Tensor | None:
        return self.maps.get(layer)


@dataclass
class JPPTransportMaps(TransportMaps):
    """Drop-in J++ linear transport maps with Jacobian filtering & corpus centering.

    Each layer's map ``maps[l]`` is a weighted combination of cluster-specific
    "expert" transport maps where noisy / high-curvature clusters are filtered
    down to zero weight, plus corpus mean residuals ``residual_means[l]`` for
    Centered J-Lens decoding.
    """

    residual_means: dict[int, torch.Tensor] = field(default_factory=dict)
    final_mean: torch.Tensor | None = None
    expert_weights: dict[int, list[float]] = field(default_factory=dict)
    expert_errors: dict[int, list[float]] = field(default_factory=dict)
    n_clusters: int = 4
    method: str = "jpp_centered"

    def get_mean(self, layer: int) -> torch.Tensor | None:
        return self.residual_means.get(layer)


def fit_transport_maps(
    bundle: ModelBundle,
    prompts: list[str],
    *,
    max_samples: int = 512,
    positions: str = "last",
) -> TransportMaps:
    """
    Estimate transport maps via least squares: h_final ≈ h_layer @ J_l.T

    Lightweight proxy for the Anthropic Jacobian E[∂h_final/∂h_l].
    """
    layer_samples: dict[int, list[torch.Tensor]] = {}
    final_samples: list[torch.Tensor] = []

    for text in prompts:
        _, states = forward_hidden_states(bundle, text)
        final = states[-1]
        if positions == "last":
            final_samples.append(final[0, -1, :].cpu())
            for layer_idx in range(len(states) - 1):
                layer_samples.setdefault(layer_idx, []).append(states[layer_idx][0, -1, :].cpu())
        else:
            seq_len = final.shape[1]
            for pos in range(seq_len):
                final_samples.append(final[0, pos, :].cpu())
                for layer_idx in range(len(states) - 1):
                    layer_samples.setdefault(layer_idx, []).append(states[layer_idx][0, pos, :].cpu())
                if len(final_samples) >= max_samples:
                    break
        if len(final_samples) >= max_samples:
            break

    maps: dict[int, torch.Tensor] = {}
    y = torch.stack(final_samples[:max_samples]).float()

    for layer_idx, samples in layer_samples.items():
        x = torch.stack(samples[: len(y)]).float()
        j_t = torch.linalg.lstsq(x, y).solution  # [hidden, hidden]
        maps[layer_idx] = j_t

    return TransportMaps(
        maps=maps,
        num_layers=bundle.num_layers,
        num_samples=len(y),
    )


def _ridge_map(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Fit J_T minimizing ||x @ J_T - y||_F^2 + ridge * ||J_T||_F^2.

    Returns J_T of shape (d_in, d_out) so y_hat = x @ J_T.
    """
    n, d = x.shape
    if n == 0:
        return np.eye(d, y.shape[1], dtype=np.float32)
    # Solve in dual space when n < d for speed & stability.
    reg = max(float(ridge), 1e-6)
    if n < d:
        gram = x @ x.T + reg * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(gram, y.astype(np.float64))
        return (x.T.astype(np.float64) @ dual).astype(np.float32)
    xtx = x.T.astype(np.float64) @ x.astype(np.float64) + reg * np.eye(d, dtype=np.float64)
    xty = x.T.astype(np.float64) @ y.astype(np.float64)
    return np.linalg.solve(xtx, xty).astype(np.float32)


def _cluster_labels(x: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    n = x.shape[0]
    k = max(1, min(int(n_clusters), n // 2))
    if k <= 1:
        return np.zeros(n, dtype=np.int64)
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    return km.fit_predict(x)


def _filter_expert_weights(
    experts: list[np.ndarray],
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    *,
    drop_fraction: float = 0.0,
    temperature: float | None = None,
) -> tuple[list[float], list[float]]:
    """Learn non-negative filtering weights over expert Jacobians on dev data.

    Noisy / high-error experts are zeroed out (Jacobian Filtering).
    Solves a constrained non-negative least squares problem over expert predictions
    and prunes experts whose individual dev error exceeds the median by a large margin.
    """
    m = len(experts)
    if m == 0:
        return [], []
    if m == 1:
        pred = x_dev @ experts[0]
        err = float(np.mean((pred - y_dev) ** 2))
        return [1.0], [err]

    preds = [x_dev @ e for e in experts]
    errors = [float(np.mean((p - y_dev) ** 2)) for p in preds]

    # Identify bad / noisy experts: error > 1.5 * median error (or explicit drop_fraction)
    med = float(np.median(errors))
    keep_mask = [e <= max(1.5 * med, med + 1e-6) for e in errors]
    if not any(keep_mask):
        best_i = int(np.argmin(errors))
        keep_mask = [i == best_i for i in range(m)]
    if drop_fraction > 0.0 and sum(keep_mask) > 1:
        n_drop = min(int(np.floor(m * drop_fraction)), sum(keep_mask) - 1)
        ranked_worst = sorted(range(m), key=lambda i: -errors[i])
        for idx in ranked_worst[:n_drop]:
            if sum(keep_mask) > 1:
                keep_mask[idx] = False

    kept_idx = [i for i, ok in enumerate(keep_mask) if ok]
    # Fit simplex weights on kept experts via projected least squares over flattened predictions.
    flat_y = y_dev.reshape(-1).astype(np.float64)
    flat_p = np.stack([preds[i].reshape(-1).astype(np.float64) for i in kept_idx], axis=1)
    gram = flat_p.T @ flat_p + 1e-6 * np.eye(len(kept_idx))
    rhs = flat_p.T @ flat_y
    raw_w = np.linalg.solve(gram, rhs)
    raw_w = np.clip(raw_w, 0.0, None)

    if float(raw_w.sum()) <= 1e-9:
        # Soft inverse-error fallback on kept experts
        t = temperature if temperature is not None else max(med, 1e-4)
        inv = np.array([np.exp(-errors[i] / t) for i in kept_idx], dtype=np.float64)
        raw_w = inv / max(float(inv.sum()), 1e-12)
    else:
        raw_w = raw_w / float(raw_w.sum())

    weights = [0.0] * m
    for pos, idx in enumerate(kept_idx):
        weights[idx] = float(raw_w[pos])
    return weights, errors


def fit_centered_jpp_from_arrays(
    layer_states: dict[int, np.ndarray],
    final_states: np.ndarray,
    *,
    n_clusters: int = 4,
    ridge: float = 1e-2,
    dev_fraction: float = 0.25,
    dev_layer_states: dict[int, np.ndarray] | None = None,
    dev_final_states: np.ndarray | None = None,
    drop_fraction: float = 0.0,
    seed: int = 0,
) -> JPPTransportMaps:
    """Fit centered J++ transport maps purely from numpy residual arrays.

    Steps (Ayonrinde & Lindsey Oct 2026 + Centered J-Lens Nov/Dec 2026):
    1. Center each layer's activations by its corpus mean ``h_bar_l`` and final
       activations by ``h_bar_final``.
    2. Partition each layer's centered training activations into ``n_clusters``
       clusters (k-means) and fit one ridge-regularized Expert Jacobian per cluster.
    3. Evaluate experts on a held-out dev split and learn filtered non-negative
       weights ``w_{i,l}`` that discard noisy/singular experts.
    4. Collapse ``J_l = sum_i w_{i,l} J_{i,l}`` into a single drop-in linear map.
    """
    y_all = np.asarray(final_states, dtype=np.float32)
    if y_all.ndim != 2:
        raise ValueError("final_states must be 2D (n_samples, hidden)")
    n = int(y_all.shape[0])
    if n < 2:
        raise ValueError("Need at least 2 samples to fit J++ transport maps")

    rng = np.random.default_rng(seed)
    if dev_layer_states is not None and dev_final_states is not None:
        train_idx = np.arange(n)
        use_external_dev = True
    else:
        perm = rng.permutation(n)
        n_dev = max(2, min(n - 2, int(round(n * dev_fraction)))) if n >= 6 else max(1, n // 3)
        dev_idx = perm[:n_dev]
        train_idx = perm[n_dev:]
        use_external_dev = False

    y_mean = y_all[train_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    y_tr = y_all[train_idx] - y_mean
    if use_external_dev:
        y_dev = np.asarray(dev_final_states, dtype=np.float32) - y_mean
    else:
        y_dev = y_all[dev_idx] - y_mean

    maps: dict[int, torch.Tensor] = {}
    residual_means: dict[int, torch.Tensor] = {}
    expert_weights: dict[int, list[float]] = {}
    expert_errors: dict[int, list[float]] = {}

    for layer_idx, x_raw in sorted(layer_states.items()):
        x_all = np.asarray(x_raw, dtype=np.float32)
        if x_all.shape[0] != n:
            raise ValueError(f"Layer {layer_idx} has {x_all.shape[0]} samples, expected {n}")
        x_mean = x_all[train_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
        x_tr = x_all[train_idx] - x_mean
        if use_external_dev:
            x_dev = np.asarray(dev_layer_states[layer_idx], dtype=np.float32) - x_mean
        else:
            x_dev = x_all[dev_idx] - x_mean

        labels = _cluster_labels(x_tr, n_clusters=n_clusters, seed=seed + int(layer_idx))
        unique_clusters = sorted(set(int(c) for c in labels))
        experts: list[np.ndarray] = []
        for cid in unique_clusters:
            mask = labels == cid
            if int(mask.sum()) < 2:
                continue
            experts.append(_ridge_map(x_tr[mask], y_tr[mask], ridge=ridge))
        if not experts:
            experts = [_ridge_map(x_tr, y_tr, ridge=ridge)]

        weights, errors = _filter_expert_weights(
            experts,
            x_dev,
            y_dev,
            drop_fraction=drop_fraction,
        )
        combined = np.zeros_like(experts[0], dtype=np.float32)
        for w, exp in zip(weights, experts):
            if w > 0.0:
                combined += float(w) * exp

        # Match TransportMaps convention: decode uses h @ transport.T,
        # where fit_transport_maps stores j_t = lstsq(x, y).solution so x @ j_t ≈ y.
        # Wait: in decode.py, h = h @ transport.T -> so transport should be j_t.T!
        # Let's check existing decode.py vs transport.py:
        # transport.py: maps[layer_idx] = j_t (shape [d, d])
        # decode.py: h = h @ transport.T
        # Store combined.T so h @ maps[l].T == h @ combined ≈ y!
        maps[int(layer_idx)] = torch.from_numpy(combined.T.copy()).float()
        residual_means[int(layer_idx)] = torch.from_numpy(x_mean.copy()).float()
        expert_weights[int(layer_idx)] = weights
        expert_errors[int(layer_idx)] = errors

    return JPPTransportMaps(
        maps=maps,
        num_layers=max(maps.keys(), default=0) + 1,
        num_samples=n,
        residual_means=residual_means,
        final_mean=torch.from_numpy(y_mean.copy()).float(),
        expert_weights=expert_weights,
        expert_errors=expert_errors,
        n_clusters=n_clusters,
        method="jpp_centered",
    )


def compute_corpus_residual_means(
    bundle: ModelBundle,
    prompts: list[str],
    *,
    max_samples: int = 256,
    positions: str = "all",
) -> dict[int, torch.Tensor]:
    """Compute per-layer corpus mean residual vectors ``h_bar_l`` for Centered J-Lens."""
    layer_sums: dict[int, torch.Tensor] = {}
    count = 0
    for text in prompts:
        _, states = forward_hidden_states(bundle, text)
        seq_len = states[0].shape[1]
        pos_list = [seq_len - 1] if positions == "last" else list(range(seq_len))
        for pos in pos_list:
            for layer_idx, st in enumerate(states):
                vec = st[0, pos, :].detach().float().cpu()
                if layer_idx not in layer_sums:
                    layer_sums[layer_idx] = vec.clone()
                else:
                    layer_sums[layer_idx] += vec
            count += 1
            if count >= max_samples:
                break
        if count >= max_samples:
            break
    if count == 0:
        return {}
    return {idx: total / float(count) for idx, total in layer_sums.items()}


def fit_jpp_transport_maps(
    bundle: ModelBundle,
    prompts: list[str],
    *,
    n_clusters: int = 4,
    max_samples: int = 512,
    positions: str = "all",
    ridge: float = 1e-2,
    dev_fraction: float = 0.25,
    drop_fraction: float = 0.0,
    seed: int = 0,
) -> JPPTransportMaps:
    """Fit Centered J++ transport maps from a Hugging Face ``ModelBundle``."""
    layer_samples: dict[int, list[np.ndarray]] = {}
    final_samples: list[np.ndarray] = []

    for text in prompts:
        _, states = forward_hidden_states(bundle, text)
        final = states[-1]
        seq_len = final.shape[1]
        pos_list = [seq_len - 1] if positions == "last" else list(range(seq_len))
        for pos in pos_list:
            final_samples.append(final[0, pos, :].detach().float().cpu().numpy())
            for layer_idx in range(len(states) - 1):
                layer_samples.setdefault(layer_idx, []).append(
                    states[layer_idx][0, pos, :].detach().float().cpu().numpy()
                )
            if len(final_samples) >= max_samples:
                break
        if len(final_samples) >= max_samples:
            break

    final_arr = np.stack(final_samples, axis=0)
    layer_arrs = {idx: np.stack(rows[: len(final_arr)], axis=0) for idx, rows in layer_samples.items()}
    result = fit_centered_jpp_from_arrays(
        layer_arrs,
        final_arr,
        n_clusters=n_clusters,
        ridge=ridge,
        dev_fraction=dev_fraction,
        drop_fraction=drop_fraction,
        seed=seed,
    )
    result.num_layers = bundle.num_layers
    return result

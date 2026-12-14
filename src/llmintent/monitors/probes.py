"""Multi-layer × multi-token white-box activation monitors (Telling FIBS, Oct 2026).

Reference:
- "Telling FIBS: Probes Effectively Detect Sabotage and Catch Unverbalized Deception"
  (arXiv:2610.12445, Oct 2026)

Includes:
- ``select_depth_layers``: pick K evenly spaced layers from 30% to 90% depth.
- ``LayerStandardizer``: per-layer mean & RMS norm standardization (Appendix A.3).
- ``LinearEnsembleProbe`` & ``MLPEnsembleProbe``: multi-layer single-token baselines.
- ``AxialProbe``: factored causal token-axis + bidirectional layer-axis attention
  transformer probe over ``(batch, n_layers, n_tokens, hidden)`` with bounded
  ``10 * tanh(z / 10)`` score output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def select_depth_layers(
    num_layers: int,
    *,
    count: int = 6,
    lo_frac: float = 0.30,
    hi_frac: float = 0.90,
) -> list[int]:
    """Select ``count`` evenly spaced layer indices across ``[lo_frac, hi_frac]`` depth."""
    if num_layers <= 1:
        return [0]
    lo = int(round(lo_frac * (num_layers - 1)))
    hi = int(round(hi_frac * (num_layers - 1)))
    lo = max(0, min(lo, num_layers - 1))
    hi = max(lo, min(hi, num_layers - 1))
    pts = np.linspace(lo, hi, num=max(1, min(int(count), hi - lo + 1)))
    out: list[int] = []
    for p in pts:
        idx = int(round(float(p)))
        if idx not in out:
            out.append(idx)
    return out


class LayerStandardizer:
    """Per-layer mean & RMS-norm standardization (arXiv:2610.12445 Appendix A.3).

    ``h_std = (h - h_bar_l) / kappa_l`` where ``kappa_l = RMS(||h - h_bar_l||)``.
    """

    def __init__(self) -> None:
        self.means: np.ndarray | None = None  # (L, D)
        self.scales: np.ndarray | None = None  # (L, 1)

    def fit(self, X: np.ndarray) -> "LayerStandardizer":
        """Fit on ``(N, L, D)`` or ``(N, L, T, D)`` activation arrays."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 3:
            means = arr.mean(axis=0)  # (L, D)
            centered = arr - means[None, :, :]
            rms = np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=0))  # (L,)
        elif arr.ndim == 4:
            means = arr.mean(axis=(0, 2))  # (L, D)
            centered = arr - means[None, :, None, :]
            rms = np.sqrt(np.mean(np.sum(centered**2, axis=-1), axis=(0, 2)))  # (L,)
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {arr.shape}")
        self.means = means.astype(np.float32)
        self.scales = np.maximum(rms, 1e-6).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.means is None or self.scales is None:
            raise RuntimeError("LayerStandardizer must be fitted before transform")
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 3:
            return (arr - self.means[None, :, :]) / self.scales[None, :, None]
        if arr.ndim == 4:
            return (arr - self.means[None, :, None, :]) / self.scales[None, :, None, None]
        raise ValueError(f"Expected 3D or 4D tensor, got shape {arr.shape}")


class LinearEnsembleProbe:
    """Multi-layer linear probe ensemble averaging calibrated log-odds across layers."""

    def __init__(self, *, C: float = 1.0, max_iter: int = 500) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.standardizer = LayerStandardizer()
        self.models: list[LogisticRegression] = []
        self.n_layers: int = 0

    def fit(self, X: np.ndarray, y: Sequence[int] | np.ndarray) -> "LinearEnsembleProbe":
        """Fit on ``(N, L, D)`` (or ``(N, L, T, D)``, using last token)."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[:, :, -1, :]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D (N, L, D) or 4D (N, L, T, D), got {arr.shape}")
        labels = np.asarray(y, dtype=np.int64).reshape(-1)
        Z = self.standardizer.fit(arr).transform(arr)
        self.n_layers = int(Z.shape[1])
        self.models = []
        for l_idx in range(self.n_layers):
            clf = LogisticRegression(C=self.C, max_iter=self.max_iter, solver="lbfgs")
            clf.fit(Z[:, l_idx, :], labels)
            self.models.append(clf)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return mean decision-function score across layers."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[:, :, -1, :]
        Z = self.standardizer.transform(arr)
        scores = np.stack(
            [clf.decision_function(Z[:, l_idx, :]) for l_idx, clf in enumerate(self.models)],
            axis=1,
        )
        return scores.mean(axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        s = self.score(X)
        return 1.0 / (1.0 + np.exp(-np.clip(s, -40.0, 40.0)))


class _LayerMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPEnsembleProbe:
    """Multi-layer 2-layer GELU MLP ensemble over last-token layer activations."""

    def __init__(self, *, hidden_dim: int = 64, epochs: int = 40, lr: float = 3e-3, seed: int = 0) -> None:
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.standardizer = LayerStandardizer()
        self.models: list[_LayerMLP] = []

    def fit(self, X: np.ndarray, y: Sequence[int] | np.ndarray) -> "MLPEnsembleProbe":
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[:, :, -1, :]
        labels = torch.tensor(np.asarray(y, dtype=np.float32).reshape(-1))
        Z = self.standardizer.fit(arr).transform(arr)
        n_layers, dim = Z.shape[1], Z.shape[2]
        torch.manual_seed(self.seed)
        self.models = []
        for l_idx in range(n_layers):
            mlp = _LayerMLP(dim, self.hidden_dim)
            opt = torch.optim.AdamW(mlp.parameters(), lr=self.lr, weight_decay=1e-2)
            x_t = torch.from_numpy(Z[:, l_idx, :])
            mlp.train()
            for _ in range(self.epochs):
                opt.zero_grad()
                logits = mlp(x_t)
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                loss.backward()
                opt.step()
            mlp.eval()
            self.models.append(mlp)
        return self

    @torch.no_grad()
    def score(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[:, :, -1, :]
        Z = self.standardizer.transform(arr)
        scores = []
        for l_idx, mlp in enumerate(self.models):
            x_t = torch.from_numpy(Z[:, l_idx, :])
            scores.append(mlp(x_t).cpu().numpy())
        return np.stack(scores, axis=1).mean(axis=1)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _AxialBlock(nn.Module):
    """One factored axial attention block: causal over tokens, bidirectional over layers."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int) -> None:
        super().__init__()
        self.norm_tok = _RMSNorm(d_model)
        self.attn_tok = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.norm_ff1 = _RMSNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, ff_dim, bias=False),
            nn.GELU(),
            nn.Linear(ff_dim, d_model, bias=False),
        )

        self.norm_lay = _RMSNorm(d_model)
        self.attn_lay = nn.MultiheadAttention(d_model, n_heads, batch_first=True, bias=False)
        self.norm_ff2 = _RMSNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, ff_dim, bias=False),
            nn.GELU(),
            nn.Linear(ff_dim, d_model, bias=False),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, L_plus_1, T, D)
        bsz, n_lay, n_tok, dim = z.shape

        # 1. Causal attention along token axis (for each layer independently)
        zt = z.reshape(bsz * n_lay, n_tok, dim)
        causal_mask = torch.triu(
            torch.ones(n_tok, n_tok, device=z.device, dtype=torch.bool), diagonal=1
        )
        nt = self.norm_tok(zt)
        at, _ = self.attn_tok(nt, nt, nt, attn_mask=causal_mask, need_weights=False)
        zt = zt + at
        zt = zt + self.ff1(self.norm_ff1(zt))
        z = zt.reshape(bsz, n_lay, n_tok, dim)

        # 2. Bidirectional attention along layer axis (for each token independently)
        zl = z.permute(0, 2, 1, 3).reshape(bsz * n_tok, n_lay, dim)
        nl = self.norm_lay(zl)
        al, _ = self.attn_lay(nl, nl, nl, need_weights=False)
        zl = zl + al
        zl = zl + self.ff2(self.norm_ff2(zl))
        z = zl.reshape(bsz, n_tok, n_lay, dim).permute(0, 2, 1, 3)
        return z


class AxialProbe(nn.Module):
    """Factored multi-layer × multi-token Axial Probe (Telling FIBS, arXiv:2610.12445).

    Takes standardized activations of shape ``(B, L, T, D_in)``, projects to ``d_p``,
    appends a learnable ``cls`` row on the layer axis, applies ``n_blocks`` axial
    blocks (causal token attention + bidirectional layer attention), and reads out
    a bounded score ``10 * tanh((u^T RMSNorm(Z_{cls, T}) + c) / 10)``.
    """

    def __init__(
        self,
        in_dim: int,
        n_layers: int,
        *,
        d_probe: int = 64,
        n_blocks: int = 2,
        n_heads: int = 4,
        ff_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_layers = int(n_layers)
        self.d_probe = int(d_probe)
        ff = int(ff_dim or d_probe * 2)

        self.in_proj = nn.Linear(in_dim, d_probe)
        self.layer_emb = nn.Parameter(torch.randn(1, n_layers + 1, 1, d_probe) * 0.02)
        self.cls_row = nn.Parameter(torch.zeros(1, 1, 1, d_probe))
        self.blocks = nn.ModuleList(
            [_AxialBlock(d_probe, n_heads, ff) for _ in range(int(n_blocks))]
        )
        self.out_norm = _RMSNorm(d_probe)
        self.out_head = nn.Linear(d_probe, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward ``x`` of shape ``(B, L, T, D_in)`` -> scores ``(B,)``."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D (B, L, T, D_in), got {tuple(x.shape)}")
        bsz, n_lay, n_tok, _ = x.shape
        if n_lay != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layers, got {n_lay}")
        h = self.in_proj(x)
        cls = self.cls_row.expand(bsz, 1, n_tok, self.d_probe)
        z = torch.cat([h, cls], dim=1) + self.layer_emb
        for blk in self.blocks:
            z = blk(z)
        cls_final = self.out_norm(z[:, -1, -1, :])  # (B, d_probe)
        raw = self.out_head(cls_final).squeeze(-1)
        return 10.0 * torch.tanh(raw / 10.0)


@dataclass
class AxialProbeFitResult:
    probe: AxialProbe
    standardizer: LayerStandardizer
    train_loss: float
    train_auroc: float
    val_auroc: float | None = None
    notes: list[str] = field(default_factory=list)


def fit_axial_probe(
    X_train: np.ndarray,
    y_train: Sequence[int] | np.ndarray,
    *,
    X_val: np.ndarray | None = None,
    y_val: Sequence[int] | np.ndarray | None = None,
    d_probe: int = 32,
    n_blocks: int = 2,
    n_heads: int = 4,
    epochs: int = 35,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> AxialProbeFitResult:
    """Standardize ``(N, L, T, D)`` activations and train an ``AxialProbe``."""
    arr = np.asarray(X_train, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D (N, L, T, D), got {arr.shape}")
    y_np = np.asarray(y_train, dtype=np.float32).reshape(-1)
    std = LayerStandardizer().fit(arr)
    Z_tr = torch.from_numpy(std.transform(arr))
    y_t = torch.from_numpy(y_np)

    torch.manual_seed(seed)
    probe = AxialProbe(
        in_dim=arr.shape[3],
        n_layers=arr.shape[1],
        d_probe=d_probe,
        n_blocks=n_blocks,
        n_heads=n_heads,
    )
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    probe.train()
    last_loss = 0.0
    for _ in range(int(epochs)):
        opt.zero_grad()
        logits = probe(Z_tr)
        loss = F.binary_cross_entropy_with_logits(logits, y_t)
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    probe.eval()
    with torch.no_grad():
        tr_scores = probe(Z_tr).cpu().numpy()
        tr_auc = float(roc_auc_score(y_np, tr_scores)) if len(set(y_np.tolist())) > 1 else 0.5
        val_auc = None
        if X_val is not None and y_val is not None:
            Z_va = torch.from_numpy(std.transform(np.asarray(X_val, dtype=np.float32)))
            va_scores = probe(Z_va).cpu().numpy()
            yv_np = np.asarray(y_val, dtype=np.float32).reshape(-1)
            val_auc = float(roc_auc_score(yv_np, va_scores)) if len(set(yv_np.tolist())) > 1 else 0.5

    return AxialProbeFitResult(
        probe=probe,
        standardizer=std,
        train_loss=last_loss,
        train_auroc=tr_auc,
        val_auroc=val_auc,
        notes=[f"AxialProbe trained for {epochs} epochs on shape {tuple(arr.shape)}"],
    )


__all__ = [
    "AxialProbe",
    "AxialProbeFitResult",
    "LayerStandardizer",
    "LinearEnsembleProbe",
    "MLPEnsembleProbe",
    "fit_axial_probe",
    "select_depth_layers",
]

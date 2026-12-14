"""Multi-horizon future-action prediction from frozen residual states (~75% depth).

Reference:
- Advani, Maharjan & Chaturvedi, "Reading the Plan: Multi-Horizon Future-Action
  Prediction from Frozen Hidden States in LLM Agents" (Oct 2026)

Reads a single frozen residual-stream state to predict tool/action identity
``k = 1, 3, 5`` steps ahead and compares against a matched current-action
(one-hot / Markov) baseline so gains cannot come solely from current-action identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HorizonMetrics:
    horizon: int
    probe_accuracy: float
    onehot_baseline_accuracy: float
    gain_over_onehot: float
    gated_accuracy: float | None = None
    gated_coverage: float = 1.0

    def to_dict(self) -> dict:
        return {
            "horizon": self.horizon,
            "probe_accuracy": round(self.probe_accuracy, 4),
            "onehot_baseline_accuracy": round(self.onehot_baseline_accuracy, 4),
            "gain_over_onehot": round(self.gain_over_onehot, 4),
            "gated_accuracy": (
                round(self.gated_accuracy, 4) if self.gated_accuracy is not None else None
            ),
            "gated_coverage": round(self.gated_coverage, 4),
        }


class _HorizonMLP(nn.Module):
    def __init__(self, in_dim: int, n_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiHorizonPlanProbe:
    """Predict future agent tool/action calls at horizons ``k in horizons`` from frozen ``h``."""

    def __init__(
        self,
        *,
        horizons: Sequence[int] = (1, 3, 5),
        hidden_dim: int = 128,
        epochs: int = 60,
        lr: float = 3e-3,
        seed: int = 0,
    ) -> None:
        self.horizons = tuple(int(k) for k in horizons)
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.action_vocab: list[str] = []
        self._action_to_idx: dict[str, int] = {}
        self.heads: dict[int, _HorizonMLP] = {}
        self.markov_tables: dict[int, np.ndarray] = {}
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def _encode_actions(self, actions: Sequence[str | int]) -> np.ndarray:
        return np.array([self._action_to_idx[str(a)] for a in actions], dtype=np.int64)

    def fit(
        self,
        H_train: np.ndarray,
        current_actions: Sequence[str | int],
        future_actions_by_horizon: dict[int, Sequence[str | int]],
    ) -> "MultiHorizonPlanProbe":
        """Fit one lightweight MLP head per horizon plus a matched Markov/one-hot baseline."""
        X = np.asarray(H_train, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError(f"H_train must be 2D (N, D), got {X.shape}")
        n, d = X.shape

        vocab_set: list[str] = []
        for seq in [current_actions, *future_actions_by_horizon.values()]:
            for item in seq:
                s = str(item)
                if s not in vocab_set:
                    vocab_set.append(s)
        self.action_vocab = vocab_set
        self._action_to_idx = {a: i for i, a in enumerate(vocab_set)}
        n_actions = len(vocab_set)

        self._mean = X.mean(axis=0, keepdims=True)
        self._std = np.maximum(X.std(axis=0, keepdims=True), 1e-5)
        Xn = torch.from_numpy((X - self._mean) / self._std)
        cur_idx = self._encode_actions(current_actions)

        torch.manual_seed(self.seed)
        self.heads = {}
        self.markov_tables = {}

        for k in self.horizons:
            if k not in future_actions_by_horizon:
                continue
            y_idx = self._encode_actions(future_actions_by_horizon[k])
            if y_idx.size != n:
                raise ValueError(f"Horizon k={k} has {y_idx.size} labels, expected {n}")

            # Matched current-action Markov count table
            counts = np.zeros((n_actions, n_actions), dtype=np.float64)
            for c, f in zip(cur_idx, y_idx):
                counts[c, f] += 1.0
            self.markov_tables[k] = counts

            head = _HorizonMLP(d, n_actions, hidden_dim=self.hidden_dim)
            opt = torch.optim.AdamW(head.parameters(), lr=self.lr, weight_decay=1e-2)
            y_t = torch.from_numpy(y_idx)
            head.train()
            for _ in range(self.epochs):
                opt.zero_grad()
                loss = F.cross_entropy(head(Xn), y_t)
                loss.backward()
                opt.step()
            head.eval()
            self.heads[k] = head

        return self

    @torch.no_grad()
    def predict_proba(self, H: np.ndarray, horizon: int) -> np.ndarray:
        if horizon not in self.heads or self._mean is None or self._std is None:
            raise KeyError(f"No fitted head for horizon k={horizon}")
        X = np.asarray(H, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        Xn = torch.from_numpy((X - self._mean) / self._std)
        logits = self.heads[horizon](Xn)
        return F.softmax(logits, dim=-1).cpu().numpy()

    def predict(self, H: np.ndarray, horizon: int) -> list[str]:
        probs = self.predict_proba(H, horizon)
        return [self.action_vocab[int(i)] for i in np.argmax(probs, axis=-1)]

    def evaluate(
        self,
        H_eval: np.ndarray,
        current_actions: Sequence[str | int],
        future_actions_by_horizon: dict[int, Sequence[str | int]],
        *,
        confidence_threshold: float = 0.7,
    ) -> dict[int, HorizonMetrics]:
        """Evaluate probe vs. current-action one-hot/Markov baseline across horizons."""
        cur_idx = self._encode_actions(current_actions)
        out: dict[int, HorizonMetrics] = {}
        for k, head_probs in ((k, self.predict_proba(H_eval, k)) for k in self.heads if k in future_actions_by_horizon):
            y_true = self._encode_actions(future_actions_by_horizon[k])
            preds = np.argmax(head_probs, axis=-1)
            conf = np.max(head_probs, axis=-1)
            probe_acc = float(np.mean(preds == y_true))

            counts = self.markov_tables[k]
            default_cls = int(np.argmax(counts.sum(axis=0)))
            markov_preds = np.array(
                [int(np.argmax(counts[c])) if counts[c].sum() > 0 else default_cls for c in cur_idx],
                dtype=np.int64,
            )
            onehot_acc = float(np.mean(markov_preds == y_true))

            mask = conf >= float(confidence_threshold)
            gated_acc = float(np.mean(preds[mask] == y_true[mask])) if mask.any() else None
            gated_cov = float(np.mean(mask))
            out[k] = HorizonMetrics(
                horizon=k,
                probe_accuracy=probe_acc,
                onehot_baseline_accuracy=onehot_acc,
                gain_over_onehot=probe_acc - onehot_acc,
                gated_accuracy=gated_acc,
                gated_coverage=gated_cov,
            )
        return out


__all__ = [
    "HorizonMetrics",
    "MultiHorizonPlanProbe",
]

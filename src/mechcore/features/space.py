"""Universal feature-space abstraction over native neuron bases."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


@dataclass
class FeatureSpace:
    method: str
    encoder: np.ndarray
    decoder: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def encode(self, activations: np.ndarray) -> np.ndarray:
        H = _as2d(activations)
        codes = H @ self.encoder
        if self.method == "sae":
            codes = np.maximum(codes, 0.0)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return _as2d(codes) @ self.decoder

    def reconstruct(self, activations: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(activations))

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "encoder_shape": list(self.encoder.shape),
            "decoder_shape": list(self.decoder.shape),
            "meta": dict(self.meta),
        }

    @classmethod
    def fit(
        cls,
        activations: np.ndarray,
        *,
        method: str = "pca",
        n_features: int = 4,
        labels: np.ndarray | None = None,
        seed: int = 0,
        basis: np.ndarray | None = None,
    ) -> "FeatureSpace":
        H = _as2d(activations)
        H = H - H.mean(axis=0, keepdims=True)
        d = H.shape[1]
        k = max(1, min(int(n_features), d))
        method = method.lower()
        if method in {"pca", "svd", "ica"}:
            _, _, vt = np.linalg.svd(H, full_matrices=False)
            decoder = vt[:k]
            encoder = decoder.T
            if method == "ica":
                rng = np.random.default_rng(seed)
                rot, _ = np.linalg.qr(rng.normal(size=(k, k)))
                decoder = rot.T @ decoder
                encoder = decoder.T
            return cls(method, encoder, decoder, {"n_features": k})
        if method == "sae":
            rng = np.random.default_rng(seed)
            encoder = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, max(k, 8)))
            codes = np.maximum(H @ encoder, 0.0)
            decoder = np.linalg.pinv(codes) @ H
            return cls("sae", encoder, decoder, {"n_features": encoder.shape[1]})
        if method in {"dictionary", "dl"}:
            return cls.fit(H, method="sae", n_features=n_features, seed=seed)
        if method in {"concept", "supervised"}:
            if labels is None:
                raise ValueError("supervised concept directions need labels")
            y = np.asarray(labels, dtype=np.float64).reshape(-1)
            direction = H.T @ (y - y.mean())
            direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
            encoder = direction.reshape(-1, 1)
            return cls("concept", encoder, encoder.T, {"n_features": 1})
        if method == "das":
            space = cls.fit(H, method="pca", n_features=k, seed=seed)
            space.method = "das"
            return space
        if method in {"custom", "user"}:
            if basis is None:
                raise ValueError("custom feature spaces need a basis")
            B = _as2d(basis)
            q, _ = np.linalg.qr(B.T if B.shape[0] < B.shape[1] else B, mode="reduced")
            decoder = q.T if q.shape[0] == d else q
            if decoder.shape[1] != d:
                decoder = q.T
            return cls("custom", decoder.T, decoder, {"n_features": decoder.shape[0]})
        if method in {"transcoder", "clt"}:
            space = cls.fit(H, method="sae", n_features=n_features, seed=seed)
            space.method = method
            return space
        raise ValueError(f"unknown feature-space method: {method}")

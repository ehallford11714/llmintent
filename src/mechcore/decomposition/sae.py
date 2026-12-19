"""Sparse feature encode/decode used by SAE ablation."""

from __future__ import annotations

import numpy as np


def encode_features(activation: np.ndarray, encoder: np.ndarray, *, k: int = 4) -> np.ndarray:
    h = np.asarray(activation, dtype=np.float64)
    codes = np.maximum(h @ np.asarray(encoder, dtype=np.float64), 0.0)
    if codes.ndim == 1:
        keep = np.argpartition(codes, -k)[-k:]
        sparse = np.zeros_like(codes)
        sparse[keep] = codes[keep]
        return sparse
    sparse = np.zeros_like(codes)
    for i, row in enumerate(codes):
        keep = np.argpartition(row, -k)[-k:]
        sparse[i, keep] = row[keep]
    return sparse


def decode_features(codes: np.ndarray, decoder: np.ndarray) -> np.ndarray:
    return np.asarray(codes, dtype=np.float64) @ np.asarray(decoder, dtype=np.float64)

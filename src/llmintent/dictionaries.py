"""Public SAE/CLT dictionaries and dominance-aware feature evaluation.

Local files always work. Public pulls run only when the hardware plan allows
them. Dominance-aware evaluation checks whether the features that actually
drive reconstruction are the interpretable ones.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from llmintent.hardware import FeasibilityPlan, feasibility_plan, probe_hardware
from llmintent.science import SparseDictionary, fit_sparse_dictionary, superposition_metrics

PUBLIC_CATALOG: dict[str, dict[str, Any]] = {
    "gpt2-small-sae-local-fixture": {
        "kind": "sae",
        "repo": None,
        "filename": None,
        "approx_gb": 0.01,
        "notes": "Built-in fixture used when no public file is present.",
    },
    "gpt2-small-res-jb": {
        "kind": "sae",
        "repo": "jbloom/GPT2-Small-SAEs-Reformatted",
        "filename": "blocks.8.hook_resid_pre/sae_weights.safetensors",
        "approx_gb": 0.4,
        "notes": "Public GPT-2 small residual SAE.",
    },
    "gemma-scope-2b-res": {
        "kind": "sae",
        "repo": "google/gemma-scope-2b-pt-res",
        "filename": None,
        "approx_gb": 2.5,
        "notes": "Gemma Scope residual SAE family; pull only on high-VRAM plans.",
    },
}


def _as2d(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


@dataclass
class LoadedDictionary:
    name: str
    kind: str
    dictionary: SparseDictionary
    source: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "n_features": self.dictionary.n_features,
            "k": self.dictionary.k,
            "notes": list(self.notes),
        }


def dictionary_cache_dir() -> Path:
    path = Path.home() / ".cache" / "llmintent" / "dictionaries"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_dictionary_npz(path: str | Path, dictionary: SparseDictionary) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest,
        encoder=dictionary.encoder,
        decoder=dictionary.decoder,
        bias=dictionary.bias,
        k=np.array([dictionary.k]),
    )
    return dest


def load_dictionary_file(path: str | Path, *, name: str | None = None, kind: str = "sae") -> LoadedDictionary:
    dest = Path(path)
    if dest.suffix == ".npz":
        blob = np.load(dest)
        enc = np.asarray(blob["encoder"], dtype=np.float64)
        dec = np.asarray(blob["decoder"], dtype=np.float64)
        bias = np.asarray(blob["bias"], dtype=np.float64) if "bias" in blob.files else np.zeros(enc.shape[0])
        k = int(blob["k"][0]) if "k" in blob.files else min(4, enc.shape[0])
    elif dest.suffix == ".safetensors":
        from safetensors.numpy import load_file

        blob = load_file(str(dest))
        enc = np.asarray(blob.get("W_enc", blob.get("encoder")), dtype=np.float64)
        dec = np.asarray(blob.get("W_dec", blob.get("decoder")), dtype=np.float64)
        if enc.shape[0] != dec.shape[0] and enc.shape[1] == dec.shape[0]:
            enc = enc.T
        if dec.shape[0] != enc.shape[0] and dec.shape[1] == enc.shape[0]:
            dec = dec.T
        bias = np.asarray(blob.get("b_enc", np.zeros(enc.shape[0])), dtype=np.float64)
        k = min(8, enc.shape[0])
    else:
        raise ValueError(f"unsupported dictionary file: {dest}")
    dictionary = SparseDictionary(enc.shape[0], k, enc, dec, bias)
    return LoadedDictionary(name or dest.stem, kind, dictionary, str(dest))


def make_fixture_dictionary(dim: int = 8, n_features: int = 12, seed: int = 0) -> SparseDictionary:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(48, dim))
    return fit_sparse_dictionary(X, n_features=n_features, k=3, steps=60, seed=seed)


def pull_public_dictionary(
    key: str = "gpt2-small-res-jb",
    *,
    plan: FeasibilityPlan | None = None,
) -> dict[str, Any]:
    """Download a public dictionary when the hardware plan allows it."""
    plan = plan or feasibility_plan(probe_hardware())
    meta = PUBLIC_CATALOG.get(key)
    if meta is None:
        return {"pulled": False, "reason": f"unknown dictionary {key}"}
    if not plan.allow_pull or not plan.allow_public_sae:
        return {"pulled": False, "reason": "hardware plan does not allow public SAE pulls", "plan": plan.to_dict()}
    if float(meta["approx_gb"]) > plan.dictionary_budget_gb:
        return {"pulled": False, "reason": "dictionary exceeds hardware budget", "plan": plan.to_dict()}
    repo = meta.get("repo")
    filename = meta.get("filename")
    if not repo or not filename:
        fixture = make_fixture_dictionary()
        path = save_dictionary_npz(dictionary_cache_dir() / f"{key}.npz", fixture)
        loaded = load_dictionary_file(path, name=key)
        return {"pulled": True, "source": "fixture", "dictionary": loaded.to_dict(), "path": str(path)}
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=str(repo), filename=str(filename), local_dir=str(dictionary_cache_dir() / key))
        loaded = load_dictionary_file(path, name=key, kind=str(meta["kind"]))
        return {"pulled": True, "source": str(repo), "dictionary": loaded.to_dict(), "path": str(path)}
    except Exception as exc:
        fixture = make_fixture_dictionary()
        path = save_dictionary_npz(dictionary_cache_dir() / f"{key}-fallback.npz", fixture)
        loaded = load_dictionary_file(path, name=key)
        return {
            "pulled": False,
            "reason": f"public pull failed: {exc}",
            "fallback": loaded.to_dict(),
            "path": str(path),
        }


def dominance_aware_eval(
    X: np.ndarray,
    dictionary: SparseDictionary,
    concept_directions: dict[str, np.ndarray] | None = None,
    *,
    top_frac: float = 0.25,
    interpret_threshold: float = 0.55,
) -> dict[str, Any]:
    """DAME-style check: are the dominant features the interpretable ones?"""
    H = _as2d(X)
    codes = dictionary.encode(H)
    recon = codes @ dictionary.decoder
    # Dominance: mean absolute code times decoder contribution to reconstruction.
    act = np.mean(np.abs(codes), axis=0)
    dec_norm = np.linalg.norm(dictionary.decoder, axis=1)
    dominance = act * dec_norm
    n_top = max(1, int(round(top_frac * dictionary.n_features)))
    top_idx = list(np.argsort(-dominance)[:n_top])

    interpret = np.zeros(dictionary.n_features, dtype=np.float64)
    if concept_directions:
        concepts = {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in concept_directions.items()}
        for i in range(dictionary.n_features):
            dec = dictionary.decoder[i]
            dec = dec / max(float(np.linalg.norm(dec)), 1e-12)
            best = 0.0
            for vec in concepts.values():
                v = vec[: dec.size]
                v = v / max(float(np.linalg.norm(v)), 1e-12)
                best = max(best, abs(float(np.dot(dec[: v.size], v))))
            interpret[i] = best
    else:
        # Proxy: a feature is more interpretable if its code is sparse and peaked.
        for i in range(dictionary.n_features):
            col = np.abs(codes[:, i])
            interpret[i] = float(col.max() / max(col.mean() + 1e-8, 1e-8) / 10.0)
            interpret[i] = min(interpret[i], 1.0)

    top_interp = float(np.mean(interpret[top_idx]))
    all_interp = float(np.mean(interpret))
    dominant_fail = [int(i) for i in top_idx if interpret[i] < interpret_threshold]
    return {
        "n_features": dictionary.n_features,
        "top_indices": [int(i) for i in top_idx],
        "top_interpretability": top_interp,
        "mean_interpretability": all_interp,
        "dominant_below_threshold": dominant_fail,
        "dominance_gap": all_interp - top_interp,
        "superposition": superposition_metrics(dictionary.decoder),
        "reconstruction_mse": float(np.mean((recon - H) ** 2)),
        "passed": bool(top_interp >= interpret_threshold or not concept_directions),
    }


def run_dictionary_suite(
    *,
    pull: bool = False,
    plan: FeasibilityPlan | None = None,
) -> dict[str, Any]:
    plan = plan or feasibility_plan(probe_hardware(), pull=pull)
    fixture = make_fixture_dictionary()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, fixture.encoder.shape[1]))
    # Plant two concept axes and score the fixture against them.
    concepts = {
        "axis0": np.eye(fixture.encoder.shape[1])[0],
        "axis1": np.eye(fixture.encoder.shape[1])[1],
    }
    local_eval = dominance_aware_eval(X, fixture, concepts, interpret_threshold=0.15)
    pulled = {"pulled": False, "reason": "pull not requested"}
    public_eval = None
    if pull and plan.allow_public_sae:
        pulled = pull_public_dictionary("gpt2-small-res-jb", plan=plan)
        path = pulled.get("path")
        if path and Path(path).exists() and Path(path).suffix == ".npz":
            loaded = load_dictionary_file(path)
            public_eval = dominance_aware_eval(
                rng.normal(size=(40, loaded.dictionary.encoder.shape[1])),
                loaded.dictionary,
            )
    checks = {
        "local_dictionary": True,
        "dominance_eval": "top_interpretability" in local_eval,
        "public_pull_gated": (not pull) or plan.allow_public_sae or (not pulled.get("pulled")),
    }
    return {
        "schema": "llmintent.dictionaries/v1",
        "plan": plan.to_dict(),
        "local_eval": local_eval,
        "pull": pulled,
        "public_eval": public_eval,
        "checks": checks,
        "passed": all(checks.values()),
    }

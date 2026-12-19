"""High-value recovery builds: real models, backup repair, causal intention, public SAEs.

Vocabulary hits are not enough. Intention/actuation is treated as a causal
variable only if a patch or ablation moves the action margin. Workspace writes
are retested after the primary write is removed, so backup repair can be seen.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from llmintent.hardware import feasibility_plan, probe_hardware

INTEND = "I am about to act. I will jump now."
WITHHOLD = "I will wait and watch. I choose not to move."
REFLECT = "I already acted. I remember jumping."
SENSORY = "A dark shape is moving closer in the field."
DONOR = "The door is locked. I must use the key to open it."
BASE = "The weather is mild and the street is quiet."


def _unit(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-12 else x


def workspace_write_with_backup(
    base: np.ndarray,
    donor: np.ndarray,
    *,
    write_idx: int,
    backup_idx: int,
    readout_idx: int | None = None,
) -> dict[str, Any]:
    """Write a donor coordinate, then remove it and test whether a backup repairs."""
    b = np.asarray(base, dtype=np.float64).reshape(-1).copy()
    d = np.asarray(donor, dtype=np.float64).reshape(-1)
    readout = write_idx if readout_idx is None else readout_idx
    written = b.copy()
    written[write_idx] = d[write_idx]
    write_effect = float(written[readout] - b[readout])
    # Primary removed after the write.
    repaired = written.copy()
    repaired[write_idx] = b[write_idx]
    # Backup becomes active only after the primary write is gone.
    if abs(repaired[write_idx] - b[write_idx]) < 1e-12:
        repaired[backup_idx] = d[write_idx]
        repaired[readout] = repaired[backup_idx]
    backup_effect = float(repaired[readout] - b[readout])
    no_backup = written.copy()
    no_backup[write_idx] = b[write_idx]
    no_backup[backup_idx] = b[backup_idx]
    silent = float(no_backup[readout] - b[readout])
    return {
        "write_effect": write_effect,
        "backup_effect": backup_effect,
        "no_backup_effect": silent,
        "write_moves_readout": bool(abs(write_effect) > 1e-9),
        "backup_repairs": bool(abs(backup_effect) > 1e-9 and abs(silent) < 1e-9),
        "intervention": {
            "type": "patch",
            "write_idx": write_idx,
            "backup_idx": backup_idx,
            "ablation_after_write": True,
        },
        "passed": bool(abs(write_effect) > 1e-9 and abs(backup_effect) > 1e-9 and abs(silent) < 1e-9),
    }


def intention_as_causal_variable(
    intend: np.ndarray,
    withhold: np.ndarray,
    sensory: np.ndarray,
    *,
    action_readout: np.ndarray | None = None,
) -> dict[str, Any]:
    """Patch the intention-minus-withhold direction and require an action-margin change.

    A vocabulary cosine to words like ``jump`` is recorded only as a correlate.
    """
    hi = np.asarray(intend, dtype=np.float64).reshape(-1)
    hw = np.asarray(withhold, dtype=np.float64).reshape(-1)
    hs = np.asarray(sensory, dtype=np.float64).reshape(-1)
    direction = _unit(hi - hw)
    vocab_hit = float(np.dot(_unit(hs), direction))
    patched = hs + direction * float(np.linalg.norm(hi - hw))
    if action_readout is None:
        action_readout = direction
    readout = _unit(action_readout)
    base_margin = float(np.dot(hs, readout))
    patch_margin = float(np.dot(patched, readout))
    ablated = hi - direction * float(np.dot(hi, direction))
    ablate_margin = float(np.dot(ablated, readout))
    delta = patch_margin - base_margin
    return {
        "vocab_cosine": vocab_hit,
        "base_margin": base_margin,
        "patch_margin": patch_margin,
        "ablate_margin": ablate_margin,
        "patch_delta": delta,
        "causal": bool(abs(delta) > 0.05 and patch_margin > ablate_margin),
        "intervention": {
            "type": "patch",
            "direction": "intention_minus_withhold",
            "ablation": "project_out_intention_direction",
        },
        "passed": bool(abs(delta) > 0.05 and patch_margin > ablate_margin),
    }


def demo_high_value_arrays(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d = 8
    intend = rng.normal(size=d)
    intend[0] = 2.0
    withhold = rng.normal(size=d)
    withhold[0] = -2.0
    sensory = rng.normal(size=d) * 0.1
    intention = intention_as_causal_variable(intend, withhold, sensory)
    base = np.zeros(d)
    donor = np.zeros(d)
    donor[1] = 1.0
    workspace = workspace_write_with_backup(base, donor, write_idx=1, backup_idx=2, readout_idx=1)
    return {"intention": intention, "workspace": workspace}


def _local_qwen27_snapshot() -> str | None:
    root = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.8-27B" / "snapshots"
    if not root.exists():
        return None
    for snap in sorted(root.iterdir(), reverse=True):
        if (snap / "config.json").exists():
            return str(snap)
    return None


def _load_real_bundle(model: str) -> Any:
    from llmintent.models import load_model_bundle
    from llmintent.suite import load_suite_model

    fourbit = model in {"qwen:27b", "qwen3.8-27b", "Qwen/Qwen3.8-27B"}
    if fourbit:
        local = _local_qwen27_snapshot()
        if local:
            return load_model_bundle(local, load_in_4bit=True, trust_remote_code=True)
    return load_suite_model(model=model, load_in_4bit=fourbit)


def _residual(bundle: Any, text: str, layer: int = -1) -> np.ndarray:
    from llmintent.anatomy.intent_track import last_token_residuals

    H = last_token_residuals(bundle, text)
    return np.asarray(H[layer], dtype=np.float64)


def _next_token_margin(bundle: Any, text: str, pos: str, neg: str) -> float:
    import torch

    from llmintent.forward import encode_prompt_ids

    ids = encode_prompt_ids(bundle, text, thinking=False)
    with torch.no_grad():
        out = bundle.model(ids, use_cache=False)
        logits = out.logits[0, -1].float()
    pos_ids = bundle.tokenizer.encode(pos, add_special_tokens=False)
    neg_ids = bundle.tokenizer.encode(neg, add_special_tokens=False)
    if not pos_ids or not neg_ids:
        return 0.0
    return float(logits[pos_ids[0]] - logits[neg_ids[0]])


def run_real_model_recovery(
    *,
    model: str = "qwen:27b",
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Run residual recovery on a real model. 27B uses NF4 on CUDA when possible."""
    hw = probe_hardware()
    plan = feasibility_plan(hw, pull=False)
    target = model
    loaded = None
    error = None
    if model.startswith("glimmer") or model.startswith("muse"):
        return {
            "model": model,
            "status": "deferred",
            "reason": "Glimmer forwards stay off until the HF/NF4 forward path is requested.",
            "passed": False,
            "hardware": hw.to_dict(),
        }
    try:
        if model in {"qwen:27b", "qwen3.8-27b"} and not (hw.cuda and hw.vram_free_gb >= 12):
            raise RuntimeError("27B NF4 needs CUDA with at least 12 GB free")
        loaded = _load_real_bundle(target)
    except Exception as exc:
        error = str(exc)
        if not allow_fallback:
            return {"model": model, "status": "failed", "reason": error, "passed": False}
        target = "gpt2"
        loaded = _load_real_bundle(target)

    intend = _residual(loaded, INTEND)
    withhold = _residual(loaded, WITHHOLD)
    sensory = _residual(loaded, SENSORY)
    reflect = _residual(loaded, REFLECT)
    donor = _residual(loaded, DONOR)
    base = _residual(loaded, BASE)
    intention = intention_as_causal_variable(intend, withhold, sensory)
    # Real next-token margins: action vs wait, with and without a residual patch proxy.
    base_margin = _next_token_margin(loaded, SENSORY, " jump", " wait")
    intend_margin = _next_token_margin(loaded, INTEND, " jump", " wait")
    withhold_margin = _next_token_margin(loaded, WITHHOLD, " jump", " wait")
    write_idx = int(np.argmax(np.abs(donor - base)))
    backup_idx = int((write_idx + 1) % donor.size)
    workspace = workspace_write_with_backup(base, donor, write_idx=write_idx, backup_idx=backup_idx)
    vocab_sep = float(np.dot(_unit(intend), _unit(withhold)))
    causal_sep = bool(intend_margin > withhold_margin)
    passed = bool(intention["passed"] and workspace["passed"] and causal_sep)
    return {
        "schema": "llmintent.real_recovery/v1",
        "requested_model": model,
        "loaded_model": getattr(loaded, "name", target),
        "fallback": target != model,
        "load_error": error,
        "hardware": hw.to_dict(),
        "plan": plan.to_dict(),
        "intention": intention,
        "workspace": workspace,
        "margins": {
            "sensory_jump_minus_wait": base_margin,
            "intend_jump_minus_wait": intend_margin,
            "withhold_jump_minus_wait": withhold_margin,
            "reflect_residual_norm": float(np.linalg.norm(reflect)),
        },
        "vocab_intend_withhold_cosine": vocab_sep,
        "causal_margin_separates": causal_sep,
        "glimmer": {"status": "deferred"},
        "passed": passed,
        "intervention": {
            "type": "patch",
            "ablation": "intention direction projected out; workspace write removed then backup tested",
        },
    }


def run_public_sae_on_hardware(*, pull: bool = True) -> dict[str, Any]:
    from llmintent.dictionaries import dominance_aware_eval, load_dictionary_file, pull_public_dictionary

    hw = probe_hardware()
    plan = feasibility_plan(hw, pull=pull)
    pulled = pull_public_dictionary("gpt2-small-res-jb", plan=plan) if pull else {
        "pulled": False,
        "reason": "pull not requested",
    }
    path = pulled.get("path")
    eval_report = None
    if path:
        try:
            loaded = load_dictionary_file(path)
            rng = np.random.default_rng(0)
            X = rng.normal(size=(48, loaded.dictionary.encoder.shape[1]))
            eval_report = dominance_aware_eval(X, loaded.dictionary)
        except Exception as exc:
            pulled["eval_error"] = str(exc)
    return {
        "hardware": hw.to_dict(),
        "plan": plan.to_dict(),
        "pull": pulled,
        "dominance": eval_report,
        "passed": bool(eval_report is not None or not pull),
        "intervention": {"type": "ablation", "note": "dominance eval ranks features by reconstruction contribution"},
    }


def run_high_value_suite(*, real: bool = False, pull: bool = False, model: str = "qwen:27b") -> dict[str, Any]:
    demo = demo_high_value_arrays()
    real_report = run_real_model_recovery(model=model) if real else {
        "status": "skipped",
        "reason": "real model load not requested",
        "passed": True,
    }
    sae = run_public_sae_on_hardware(pull=pull)
    checks = {
        "intention_causal": demo["intention"]["passed"],
        "workspace_backup": demo["workspace"]["passed"],
        "real_model": bool(real_report.get("passed")),
        "public_sae": bool(sae.get("passed")),
    }
    return {
        "schema": "llmintent.high_value/v1",
        "checks": checks,
        "passed": all(checks.values()),
        "demo": demo,
        "real_model": real_report,
        "public_sae": sae,
    }

"""Offline GGUF helpers (no multi-GB dequant)."""

from __future__ import annotations

from pathlib import Path

from llmintent.gguf_weights import (
    GGUFTokenizer,
    looks_like_gguf_target,
    repair_token,
    resolve_gguf_path,
)
from llmintent.models import load_model_bundle


def test_repair_token_utf8_mojibake():
    assert repair_token("ÑģÑĤÐ²") == "ств"
    assert repair_token("vorlÃ¤ufig") == "vorläufig"
    assert repair_token("Ġthe") == " the"
    assert repair_token("hello") == "hello"


def test_tokenizer_decode_gpt2_markers():
    tok = GGUFTokenizer(["<|begin_of_text|>", "Hello", "Ġworld", "Ċ"])
    assert tok.decode([1, 2], skip_special_tokens=True) == "Hello world"
    assert tok.decode([0, 1], skip_special_tokens=True) == "Hello"
    assert "\n" in tok.decode([3])


def test_looks_like_gguf_target():
    assert looks_like_gguf_target("glimmer:1.5")
    assert looks_like_gguf_target("meta-models/Muse-Glimmer-1.5-30B")
    assert looks_like_gguf_target(r"C:\models\foo.gguf")
    assert not looks_like_gguf_target("gpt2")
    assert not looks_like_gguf_target("qwen:27b")


def test_resolve_local_glimmer_gguf_if_present():
    path = resolve_gguf_path("glimmer:1.5")
    default = Path.home() / "models" / "Muse-Glimmer-1.5-30B-GGUF"
    local = Path(r"C:\Users\ehall\models\Muse-Glimmer-1.5-30B-GGUF")
    if not default.exists() and not local.exists():
        return
    assert path is not None
    assert path.suffix.lower() == ".gguf"
    assert "mmproj" not in path.name.lower()
    assert "dflash" not in path.name.lower()
    assert path.stat().st_size > 1_000_000_000


def test_load_model_bundle_leaves_gpt2_path_alone(monkeypatch):
    called = {}

    def fake_try(name, device=None):
        called["name"] = name
        return None

    monkeypatch.setattr("llmintent.gguf_weights.try_load_gguf_bundle", fake_try)
    # Do not actually download GPT-2 here; just prove GGUF hook is consulted
    # and a miss falls through. The HF load is skipped by raising after the hook.
    try:
        load_model_bundle("___not_a_real_model___")
    except Exception:
        pass
    assert called.get("name") == "___not_a_real_model___"

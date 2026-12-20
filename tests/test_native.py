"""Conformance for the optional Rust library and the portable CLI."""
from __future__ import annotations

import io
import json
import os
import sys
from hashlib import sha256

import numpy as np
import pytest
import torch

from llmintent import metrics
from llmintent.native import NativeEngine, SOURCE, doctor
from llmintent.native.__main__ import main
from llmintent.suite.resolve import resolve_model_id
from mechcore.core.node import NodeRef
from mechcore.interventions.ops import Ablate, Patch, Project, Steer
from mechcore.model import Model


@pytest.fixture(scope="module")
def native():
    if not os.environ.get("LLMINTENT_NATIVE_LIB"):
        pytest.skip("build the optional library and set LLMINTENT_NATIVE_LIB")
    return NativeEngine()


def test_distribution_and_diagnostics(monkeypatch):
    monkeypatch.delenv("LLMINTENT_NATIVE_LIB", raising=False)
    with pytest.raises(ValueError, match="library path"):
        NativeEngine()
    report = doctor()
    assert report["os"] and report["interpreter"] == sys.executable
    assert not report["library_exists"]
    for file in ("Cargo.lock", "Cargo.toml", "build.rs", "src/ffi.rs", "src/lib.rs", "src/tools.rs",
                 "CMakeLists.txt", "llmintentConfig.cmake.in", "include/llmintent.hpp",
                 "include/llmintent.h", "tests/smoke.cpp", "examples/intervene.rs"):
        assert (SOURCE / file).is_file(), file


def test_platform_independent_prompt():
    prompt = "A café in 東京"
    rng = np.random.default_rng(int.from_bytes(sha256(prompt.encode()).digest()[:8], "little"))
    expected = rng.normal(size=8)
    expected[0] += 0.15 * len(prompt)
    trace = Model.array().trace(prompt)
    np.testing.assert_array_equal(trace[NodeRef(component="embed", tensor="output")], expected)


@pytest.mark.parametrize("path", [r"C:\model cache\東京", r"\\server\ml share\a", "/tmp/naïve model"])
def test_model_path_from_env(path, monkeypatch):
    monkeypatch.delenv("LLMINTENT_FAMILY", raising=False)
    monkeypatch.setenv("LLMINTENT_MODEL", path)
    assert resolve_model_id() == path
    assert resolve_model_id(model=path) == path


def test_bridge_json(monkeypatch, capsys):
    text = 'I hear a song ♫ "quoted" | $HOME\nNext line'
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"text": text})))
    assert main(["call", "li_compile"]) == 0
    response = json.loads(capsys.readouterr().out)
    assert "auditory" in response["regions"]
    for name, payload in (("li_bad", "{}"), ("li_compile", "[]"), ("li_compile", "{}"),
                          ("li_compile", "bad-json")):
        monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
        assert main(["call", name]) == 1
        captured = capsys.readouterr()
        assert not captured.out and captured.err


def test_auto_device_and_hardware(monkeypatch, tmp_path):
    from llmintent.hardware import feasibility_plan, probe_hardware
    from llmintent.suite.resolve import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setenv("LLMINTENT_DEVICE", "auto")
    assert resolve_device() == "mps"
    assert resolve_device("cpu") == "cpu"
    hw = probe_hardware(tmp_path / "not created" / "新")
    assert hw.device == "mps" and not hw.cuda and hw.disk_free_gb > 0
    assert not feasibility_plan(hw).allow_pull
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device() == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device() == "cpu"


@pytest.mark.parametrize("width", [1, 7, 128, 4096])
def test_native_vs_python_metrics(native, width):
    rng = np.random.default_rng(width)
    x = rng.normal(size=width * 2)[::2]
    y = rng.normal(size=width)
    p, q = [torch.tensor(v).softmax(dim=0) for v in (x, y)]
    assert native.entropy(p) == pytest.approx(metrics.shannon_entropy(p), abs=1e-12)
    assert native.kl_divergence(p, q) == pytest.approx(metrics.kl_divergence(p, q), abs=1e-12)
    cos = metrics.cosine_intensity(torch.tensor(x), torch.tensor(y))
    assert native.cosine_intensity(x, y) == pytest.approx(cos, abs=1e-6)
    assert native.sso_score(x[0], y[0]) == pytest.approx(metrics.calculate_sso_score(x[0], y[0]))
    actual = native.summarize_logits(x + 10000)
    assert actual.top_index == int(p.argmax())
    assert actual.probability == pytest.approx(float(p.max()))
    assert actual.entropy == pytest.approx(metrics.shannon_entropy(p), abs=1e-10)


def test_native_vs_mechcore(native):
    model = Model.array()
    ref = NodeRef(layer=2, component="residual", tensor="post")
    x = model.trace("donor A")[ref]
    y = model.trace("donor B")[ref]
    old = x.copy()
    ids = (0, 4, 7)
    for intervention, result in (
        (Patch(target=ref, source=y, indices=ids), native.patch(x, y, ids)),
        (Ablate(target=ref, indices=ids), native.ablate(x, ids)),
        (Steer(target=ref, direction=y, coefficient=.4), native.steer(x, y, .4)),
        (Project(target=ref, basis=y), native.project_out(x, y)),
    ):
        np.testing.assert_allclose(intervention.apply(x), result, atol=1e-12)
        expected = model.intervene("donor A", [intervention]).logits
        np.testing.assert_allclose(native.readout(result, model.readout.T), expected, atol=1e-12)
    np.testing.assert_array_equal(x, old)
    np.testing.assert_array_equal(native.ablate(x, []), old)
    np.testing.assert_array_equal(native.project_out(x, np.zeros_like(x)), old)


def test_native_errors(native):
    with pytest.raises(IndexError):
        native.patch([1], [2], [-1])
    with pytest.raises(IndexError):
        native.ablate([1], [1])
    for bad in (
        lambda: native.kl_divergence([1], [.5, .5]),
        lambda: native.entropy([-.2, 1.2]),
        lambda: native.entropy([.2, .3]),
        lambda: native.summarize_logits([np.inf]),
        lambda: native.summarize_logits([np.nan]),
        lambda: native.summarize_logits([]),
        lambda: native.readout([2], [[1, 2]]),
        lambda: native.steer([1], [1, 2]),
        lambda: native.patch([1], [1, 2], [0]),
    ):
        with pytest.raises(ValueError):
            bad()

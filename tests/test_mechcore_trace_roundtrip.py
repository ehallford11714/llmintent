"""Offline persistence of live activation selections and older TraceStore files."""

import json

import numpy as np
import pytest

from mechcore import NodeRef, State, Trace
from mechcore.storage.trace_store import TraceStore


@pytest.mark.parametrize(
    "ref",
    [
        NodeRef(layer=1, component="attention", tensor="z", index=0, token=-1),
        NodeRef(component="custom", path="blocks.0.attn.hook_z"),
        NodeRef(component="custom", path="Encoder/SelfAttention"),
        NodeRef(component="custom", path="E12/S5"),
        NodeRef(component="custom", path="M=audio"),
        NodeRef(component="custom", path="P=example"),
        NodeRef(component="fusion", modality="vision+text"),
        NodeRef(
            layer=2,
            component="expert",
            expert=0,
            step=4,
            modality="text/image",
            path="E3",
        ),
    ],
)
def test_address_round_trip(ref):
    assert NodeRef.parse(ref.key()) == ref


def test_stable_hook_address_and_legacy_modality():
    raw = "blocks.0.attn.hook_z"
    assert NodeRef.parse(raw).key() == f"L*/custom/-/I*/output/T*/{raw}"
    legacy = "L*/fusion/-/I*/output/T*/vision+text"
    assert NodeRef.parse(legacy) == NodeRef(component="fusion", modality="vision+text")
    assert NodeRef.parse(legacy).key() == legacy
    path = NodeRef(component="fusion", path="vision+text")
    assert path.key() != legacy and NodeRef.parse(path.key()) == path


def test_cold_read_preserves_sites_and_features(tmp_path):
    ref = NodeRef(layer=0, component="attention", index=1, tensor="z", token=3)
    alias = NodeRef(component="custom", path="blocks.0.attn.hook_z")
    values = np.arange(48).reshape(2, 4, 2, 3)
    trace = Trace("test", tokens=["a", "b"], meta={"model_id": "tiny"})
    trace.logits = np.ones((2, 4, 18), dtype=np.float32)
    trace.add(State(ref, values[:, 3, 1], meta={"selected": True, "hook": alias.path}))
    trace.add(State(alias, values, kind="gradient"))
    original = TraceStore(root=str(tmp_path))
    original.put("run.1", trace)
    cold = TraceStore(root=str(tmp_path))
    restored = cold.get("run.1")
    assert restored is not None
    assert restored.to_dict() == trace.to_dict()
    assert restored.logits.dtype == trace.logits.dtype
    np.testing.assert_array_equal(restored.logits, trace.logits)
    for state in trace:
        assert restored.get(state.ref).to_dict() == state.to_dict()
        np.testing.assert_array_equal(restored[state.ref], state.value)
    np.testing.assert_array_equal(restored.get(ref).select(), values[:, 3, 1])
    assert cold.to_feature_frame() == original.to_feature_frame()


def test_legacy_json_and_overwrite(tmp_path):
    ref = NodeRef(layer=1, tensor="post")
    payload = {"prompt": "x", "logits": [1, 2], "sites": {ref.key(): [[1, -2]]}}
    (tmp_path / "run.json").write_text(json.dumps(payload), encoding="utf-8")
    store = TraceStore(root=str(tmp_path))
    assert store.get("absent") is None
    previous = store.get("run")
    np.testing.assert_array_equal(previous[ref], [[1, -2]])
    np.testing.assert_array_equal(previous.logits, [1, 2])
    new = Trace("x")
    new.add(State(ref, np.empty((1, 0, 3))))
    store.put("run", new)
    restored = TraceStore(root=str(tmp_path)).get("run")
    assert restored.logits is None
    assert restored[ref].shape == (1, 0, 3)


def test_failed_write_does_not_replace_previous_trace(tmp_path):
    store = TraceStore(root=str(tmp_path))
    store.put("run", Trace("clean"))
    with pytest.raises(TypeError, match="object arrays"):
        store.put("run", Trace("failed", logits=np.array([object()])))
    assert (
        store.get("run").prompt
        == TraceStore(root=str(tmp_path)).get("run").prompt
        == "clean"
    )
    with pytest.raises(ValueError, match="file names"):
        store.put("../bad", Trace("failed"))

"""MechanisticCore expansion: graph, differential, features, circuits, causal."""

from __future__ import annotations

import numpy as np

from mechcore.algebra import experiment_pipeline
from mechcore.benchmarks import run_core_benchmarks
from mechcore.causal.dose import dose_response
from mechcore.causal.interactions import causal_interactions
from mechcore.causal.mediation import mediate
from mechcore.circuits.discovery import discover_circuit
from mechcore.core.node import NodeRef
from mechcore.differential.engine import jacobian_fd, jvp, vjp
from mechcore.features.space import FeatureSpace
from mechcore.graph.extract import extract_graph
from mechcore.graph.multiscale import coarsen_graph
from mechcore.graph.registry import architecture_graph, list_architectures
from mechcore.instrumentation.cache import ActivationCache, CaptureContract
from mechcore.interventions.ops import Patch
from mechcore.model import ArrayModel
from mechcore.planted import dose_curve, mediation_data, redundant_pair_effect
from mechcore.runtime.parity import numerical_parity
from mechcore.suite import run_mechcore_suite
from mechcore.validation.hypothesis import CausalHypothesis, RandomDirection


def test_core_benchmarks_pass():
    report = run_core_benchmarks()
    assert report["passed"]
    assert report["checks"]["linear_jacobian"]
    assert report["checks"]["mediation_recovers_planted"]


def test_suite_v2_includes_core():
    report = run_mechcore_suite()
    assert report["passed"]
    assert report["schema"] == "mechcore.suite/v2"
    assert report["core"]["passed"]


def test_multiscale_graph_and_registry():
    model = ArrayModel()
    graph = extract_graph(model, granularity="operation", include_weights=True)
    coarse = coarsen_graph(graph, granularity=1)
    assert len(coarse.nodes) < len(graph.nodes)
    assert {"transformer", "moe", "ssm", "rnn", "vit", "multimodal", "diffusion"} <= set(list_architectures())
    assert architecture_graph("moe").architecture == "moe"


def test_differential_linear_and_model():
    J = jacobian_fd(lambda z: np.array([z[0] + z[1], z[0] - z[1]]), np.array([0.2, -0.1]))
    assert np.allclose(J, np.array([[1.0, 1.0], [1.0, -1.0]]), atol=1e-3)
    j = jvp(lambda z: z ** 2, np.array([3.0]), np.array([1.0]))
    assert abs(float(j[0]) - 6.0) < 1e-2
    g = vjp(lambda z: z ** 2, np.array([3.0]), np.array([1.0]))
    assert abs(float(g[0]) - 6.0) < 1e-2
    model = ArrayModel()
    node = NodeRef(layer=0, component="residual", tensor="post")
    report = model.differentiate(node.key(), "logits", method="jvp")
    assert report["norm"] > 0


def test_feature_spaces_and_cache(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 6))
    for method in ("pca", "svd", "sae", "das", "ica"):
        space = FeatureSpace.fit(X, method=method, n_features=3)
        codes = space.encode(X)
        assert codes.shape[0] == 20
    labels = (X[:, 0] > 0).astype(float)
    concept = FeatureSpace.fit(X, method="concept", labels=labels)
    assert concept.encode(X).shape[1] == 1
    model = ArrayModel()
    trace = model.trace("cache me")
    cache = ActivationCache(disk_dir=str(tmp_path), compress=True)
    contract = CaptureContract(model.model_id, tuple(trace.states), "cache me")
    cache.put(contract, trace)
    loaded = cache.get(contract)
    assert loaded is not None
    assert loaded.logits is not None


def test_circuit_causal_and_algebra():
    model = ArrayModel()
    circuit = discover_circuit(model, "circuit prompt", method="eap_ig", keep=1)
    report = circuit.validate(model, "circuit prompt")
    assert "faithfulness" in report
    planted = mediation_data()
    med = mediate(total_effect=float(planted["total"]), direct_effect=float(planted["direct"]))
    assert abs(med["indirect_effect"] - 0.56) < 1e-9
    inter = causal_interactions(["A", "B"], redundant_pair_effect, order=2)
    assert inter["interactions"][0]["interaction"] > 0
    dose = dose_response([-2, 0, 2], dose_curve)
    assert dose["range"] > 1
    hyp = CausalHypothesis("planted", "planted", "y", controls=[RandomDirection()]).test(
        effect_fn=lambda name: 0.7 if name == "planted" else 0.01,
        bootstrap=32,
    )
    assert hyp["beats_controls"]
    clean = model.trace("algebra")
    node = NodeRef(layer=1, component="residual", tensor="post")
    pipe = experiment_pipeline(model, "algebra", [Patch(target=node, source=clean[node] + 0.3)])
    assert pipe["composition"] == "V∘C∘I∘O"
    native = model.intervene("algebra", [])
    assert numerical_parity(clean.logits, native.logits)["parity"]

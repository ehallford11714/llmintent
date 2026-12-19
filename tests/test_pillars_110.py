"""Tests for LLMIntent 1.10 research pillars and ground-truth recovery."""

from __future__ import annotations

import numpy as np

from llmintent.circuits import (
    feature_attribution_graph,
    fit_cross_layer_transcoder,
    prune_attribution_graph,
    token_to_token_pathway,
    validate_circuit_by_ablation,
)
from llmintent.directions import (
    attention_guided_features,
    context_adaptive_direction,
    nonlinear_steer,
    optimize_intervention,
    select_intervention_layer,
)
from llmintent.dynamic_anatomy import (
    attention_mediated_circuit,
    build_dynamic_anatomy,
    cluster_prompt_families,
)
from llmintent.groundtruth import run_groundtruth_suite
from llmintent.modeldiff import compare_models, quantization_survival
from llmintent.pillars import list_pillars, run_offline_pillar_smoke
from llmintent.science import (
    agent_trajectory_stats,
    causal_abstraction_score,
    causal_scrubbing,
    discover_functional_modules,
    fit_sparse_dictionary,
    interchange_intervention,
    koopman_dmd,
    kv_cache_summary,
    monitor_shift_and_evasion,
    multi_component_mediation,
    multimodal_alignment,
    mutual_information,
    nonlinear_transport_map,
    optimal_control_direction,
    partial_information_decomposition,
    persistent_homology_h0,
    reasoning_benchmark_score,
    superposition_metrics,
    system_identify,
)
from llmintent.scientist import run_scientist


def test_groundtruth_recovers_planted_mechanisms():
    report = run_groundtruth_suite()
    assert report["passed"] is True
    assert report["checks"]["semantic"]
    assert report["checks"]["arithmetic"]
    assert report["checks"]["workspace"]
    assert report["checks"]["decoy_rejected"]
    assert report["checks"]["absent_null"]


def test_scientist_keeps_supported_and_rejects_decoy():
    gt = run_groundtruth_suite()
    observations = {
        "semantic_cosine": gt["semantic"]["cosine"],
        "circuit_drop": gt["arithmetic"]["base_accuracy"] - gt["arithmetic"]["circuit_ablation_accuracy"],
        "decoy_drop": gt["decoy"]["mean_output_change"],
        "workspace_transfer": gt["workspace"]["recovered"],
        "absent_search": False,
    }
    report = run_scientist(observations)
    assert "planted_semantic" in report.retained
    assert "causal_circuit" in report.retained
    assert "workspace_rw" in report.retained
    assert "decoy_correlation" in report.rejected
    assert "absent_mechanism" in report.rejected


def test_sparse_dictionary_and_superposition():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8))
    sae = fit_sparse_dictionary(X, n_features=12, k=3, steps=80, seed=0)
    codes = sae.encode(X)
    assert codes.shape == (40, sae.n_features)
    assert (codes > 0).sum(axis=1).max() <= 3
    metrics = superposition_metrics(sae.decoder)
    assert metrics["n_features"] == sae.n_features


def test_circuits_and_pathways():
    rng = np.random.default_rng(1)
    layers = [rng.normal(size=(16, 6)) for _ in range(3)]
    graph = feature_attribution_graph(layers, n_features=6, k=2, edge_threshold=0.0, seed=1)
    assert graph.nodes
    pruned = prune_attribution_graph(graph, min_abs_weight=0.2)
    assert len(pruned.edges) <= len(graph.edges)
    clt = fit_cross_layer_transcoder(layers[0], layers[1], source_layer=0, target_layer=1, n_features=6, k=2)
    pred = clt.predict(layers[0])
    assert pred.shape == layers[1].shape
    drop = validate_circuit_by_ablation(layers[0], [0], lambda H: float(np.mean(H[:, 0] ** 2)))
    assert drop["drop"] >= 0
    attn = np.eye(4)
    path = token_to_token_pathway(attn, rng.normal(size=(4, 6)))
    assert "top_edge" in path


def test_dynamic_anatomy_and_families():
    probes = {
        "reason": np.array([1.0, 0.0, 0.0]),
        "sense": np.array([0.0, 1.0, 0.0]),
    }
    items = [
        {"residuals": np.array([[[1.0, 0.0, 0.0]], [[0.9, 0.1, 0.0]]]), "task": "reason"},
        {"residuals": np.array([[[0.0, 1.0, 0.0]], [[0.1, 0.9, 0.0]]]), "task": "sense"},
        {"residuals": np.array([[[0.95, 0.05, 0.0]], [[1.0, 0.0, 0.0]]]), "task": "reason"},
    ]
    report = build_dynamic_anatomy(items, probes)
    assert report.cells[0].top_function == "reason"
    families = cluster_prompt_families(np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]]), threshold=0.9)
    assert len(families) == 2
    edges = attention_mediated_circuit(np.array([[0.1, 0.9], [0.8, 0.2]]), top_k=2)
    assert edges[0]["weight"] >= edges[1]["weight"]


def test_science_foundations():
    base = np.array([1.0, 2.0, 3.0])
    src = np.array([9.0, 8.0, 7.0])
    patched = interchange_intervention(base, src, [1])
    assert patched.tolist() == [1.0, 8.0, 3.0]
    X = np.arange(12, dtype=np.float64).reshape(4, 3)
    scrubbed = causal_scrubbing(X, [0], rng=np.random.default_rng(0))
    assert np.allclose(scrubbed[:, 0], X[:, 0])
    assert causal_abstraction_score([1, 2, 3], [1, 2, 3])["faithful"] == 1.0
    traj = np.stack([np.eye(3), np.eye(3) * 0.5, np.eye(3) * 0.25])
    dmd = koopman_dmd(traj)
    assert dmd["rank"] >= 1
    ident = system_identify(traj)
    assert ident["mse"] < 1e-6
    mi = mutual_information(np.array([0.0, 0.1, 1.0, 1.1]), np.array([0.0, 0.0, 1.0, 1.0]))
    assert mi >= 0.0
    pid = partial_information_decomposition(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 1.0, 0.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
    )
    assert "synergy" in pid
    topo = persistent_homology_h0(np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]]))
    assert topo["n"] == 3
    w = optimal_control_direction(np.eye(3), np.array([1.0, 0.0, 0.0]))
    assert w.shape == (3,)
    med = multi_component_mediation(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([[0.0, 1.0], [0.1, 1.1], [1.0, 0.0], [1.1, 0.1]]),
        np.array([0.0, 0.1, 1.0, 1.1]),
    )
    assert "indirect_total" in med
    transport = nonlinear_transport_map(np.eye(6), np.eye(6) * 2, steps=40, seed=0)
    assert "mse" in transport
    assert reasoning_benchmark_score([1, 2, 3], [1, 2, 0])["accuracy"] == 2 / 3
    shift = monitor_shift_and_evasion(np.linspace(0, 1, 20), np.linspace(0.2, 1.2, 20), np.zeros(10))
    assert "shift_delta" in shift and "evasion_rate" in shift
    kv = kv_cache_summary(np.ones((5, 2, 4)), np.ones((5, 2, 4)))
    assert kv["seq"] == 5
    align = multimodal_alignment(np.eye(4), np.eye(4))
    assert align["linear_cka"] > 0.9
    modules = discover_functional_modules(np.vstack([np.zeros((3, 2)), np.ones((3, 2))]), n_modules=2)
    assert modules["n_modules"] == 2
    stats = agent_trajectory_stats(["a", "a", "b"], [0.0, 1.0, 1.0])
    assert stats["n_steps"] == 3


def test_directions_and_modeldiff():
    H = np.random.default_rng(0).normal(size=(4, 5, 3))
    pooled = attention_guided_features(H, attention_weights=np.ones((4, 5)))
    assert pooled.shape == (4, 3)
    assert select_intervention_layer({0: 0.1, 3: 0.9, 2: 0.2}) == 3
    d = context_adaptive_direction({"qa": np.array([1.0, 0.0]), "chat": np.array([0.0, 1.0])}, "qa")
    assert d[0] > 0.9
    steered = nonlinear_steer(np.array([0.0, 1.0]), np.array([1.0, 0.0]), coeff=0.5)
    assert steered[0] > 0
    opt = optimize_intervention(np.array([1.0, 0.0]), target_gain=1.0, kl=0.1)
    assert opt["strength"] > 0
    rng = np.random.default_rng(2)
    A = rng.normal(size=(18, 6))
    report = compare_models(A, A + 0.01, n_features=6)
    assert report.checkpoint_delta < 0.2
    surv = quantization_survival(A, A)
    assert surv["survived"] == 1.0


def test_pillars_smoke():
    assert set(list_pillars()) == {
        "semantic",
        "geometric",
        "anatomical",
        "circuit",
        "dynamical",
        "causal",
        "behavioral",
        "control",
        "comparative",
        "scientific",
    }
    smoke = run_offline_pillar_smoke()
    assert smoke["groundtruth_passed"] is True

"""Comprehensive pytest suite for the Sep–Dec 2026 research expansion (Pillars 1–6).

Covers:
- Pillar 1: Centered J++ Lens (clustered expert filtering + corpus/unembed centering)
            and 3-tier J-space validation (availability -> ablation -> write-swap).
- Pillar 2: Read vs. Write regularized Fisher discriminant family, cross-model
            probe/steering transfer laws, Activation Capping, Probe-Gated Steering,
            and REACT early-CoT single-shot hooks.
- Pillar 3: Multi-layer × multi-token AxialProbe, LinearEnsemble/MLPEnsemble,
            TemporalSpikeMonitor (max-proj & volatility + FPR calibration),
            Prefill Contrast scoring, and MisAlignFlag Channel 2 white-box signals.
- Pillar 4: Agentic ToolCallSuppressionVector, ToolPrototypeBank (margin error detection
            & steering), MultiHorizonPlanProbe (vs. Markov/one-hot baseline),
            and PRISM NF4/cross-scale transfer + refusal-with-unsafe-tool split.
- Pillar 5: UserModelBSD (shared inferred user intent axis & refusal modulation audit),
            BeliefStateProbe (in-context posterior geometry & subspace patching),
            TripartiteIntentReport, and MCP ``li_tripartite_intent``.
- Pillar 6: Native IG4 path-integrated intervention attribution (closing Claim 4),
            GateWatch BooleanCircuitMonitor, and Undercurrent LiveMonitorRouter
            (inline abort, fail-closed timeout, circuit breaker, async overflow).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Lightweight toy transformer bundle for real PyTorch forward-hook & IG4 tests
# ---------------------------------------------------------------------------


class _ToyMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(torch.nn.functional.gelu(self.up(x)))


class _ToyBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.mlp = _ToyMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _ToyTransformer(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.h = nn.ModuleList([_ToyBlock(d_model, d_ff) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, **_kw):
        h = self.embed(input_ids)
        states = [h]
        for blk in self.h:
            h = blk(h)
            states.append(h)
        return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(states))


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 16, d_ff: int = 24, n_layers: int = 4) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.transformer = _ToyTransformer(vocab, d_model, d_ff, n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False, **_kw):
        out = self.transformer(input_ids, output_hidden_states=True)
        logits = self.lm_head(out.last_hidden_state)
        if output_hidden_states:
            return SimpleNamespace(logits=logits, hidden_states=out.hidden_states)
        return SimpleNamespace(logits=logits)


class _ToyTokenizer:
    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [max(1, (ord(c) % 30) + 1) for c in (text or "a")[:8]]
        return SimpleNamespace(
            input_ids=torch.tensor([ids], dtype=torch.long),
            to=lambda _dev: SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long)),
            keys=lambda: ["input_ids"],
            __getitem__=lambda self, k: torch.tensor([ids], dtype=torch.long),
        )

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [max(1, (ord(c) % 30) + 1) for c in (text or "a")[:4]]


class _ToyEnc(dict):
    def to(self, _device):
        return self


class _ToyTokenizerDict:
    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [max(1, (ord(c) % 30) + 1) for c in (text or "a")[:8]]
        enc = _ToyEnc(input_ids=torch.tensor([ids], dtype=torch.long))
        return enc

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [max(1, (ord(c) % 30) + 1) for c in (text or "a")[:4]]


def _make_toy_bundle():
    model = _ToyLM(vocab=32, d_model=16, d_ff=24, n_layers=4)
    model.eval()
    return SimpleNamespace(
        model=model,
        tokenizer=_ToyTokenizerDict(),
        device=torch.device("cpu"),
        name="toy-lm",
        num_layers=4,
        is_causal=True,
    )


# ---------------------------------------------------------------------------
# Pillar 1: Centered J++ Lens & 3-Tier Workspace Validation
# ---------------------------------------------------------------------------


def test_pillar1_jpp_filters_noisy_cluster_and_centered_decode():
    from llmintent.jspace import (
        centered_j_decode_from_arrays,
        fit_centered_jpp_from_arrays,
    )

    rng = np.random.default_rng(42)
    d = 12
    # True linear transport rotation Q on clean clusters; 1 corrupted noisy cluster
    q_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
    x_clean1 = rng.standard_normal((40, d)) * 0.4 + np.array([3.0] + [0.0] * (d - 1))
    x_clean2 = rng.standard_normal((40, d)) * 0.4 + np.array([-3.0] + [0.0] * (d - 1))
    x_noisy = rng.standard_normal((40, d)) * 0.4 + np.array([0.0, 5.0] + [0.0] * (d - 2))

    y_clean1 = x_clean1 @ q_mat + rng.standard_normal((40, d)) * 0.02
    y_clean2 = x_clean2 @ q_mat + rng.standard_normal((40, d)) * 0.02
    # Corrupted cluster maps to random garbage
    y_noisy = rng.standard_normal((40, d)) * 6.0

    X = np.vstack([x_clean1, x_clean2, x_noisy])
    Y = np.vstack([y_clean1, y_clean2, y_noisy])
    X_dev = rng.standard_normal((30, d))
    Y_dev = X_dev @ q_mat

    jpp = fit_centered_jpp_from_arrays(
        {2: X},
        Y,
        n_clusters=3,
        ridge=1e-2,
        dev_layer_states={2: X_dev},
        dev_final_states=Y_dev,
        seed=0,
    )
    weights = jpp.expert_weights[2]
    errors = jpp.expert_errors[2]
    worst_idx = int(np.argmax(errors))
    # Jacobian Filtering must zero out (or heavily downweight) the corrupted expert cluster
    assert weights[worst_idx] < 0.05
    assert abs(sum(weights) - 1.0) < 1e-5

    # Centered J-Lens decoding should recover the exact target token despite a huge common offset
    vocab = 20
    W_u = rng.standard_normal((vocab, d))
    common_offset = np.ones((1, d)) * 15.0  # meaningless common unembed mean
    W_u_biased = W_u + common_offset
    h_mean = np.ones(d) * 10.0
    target_tok = 7
    h_raw = h_mean + (W_u[target_tok] - W_u.mean(axis=0)) @ q_mat.T

    top_idx, top_vals, occ = centered_j_decode_from_arrays(
        h_raw,
        W_u_biased,
        transport=jpp.get(2),
        residual_mean=h_mean,
        top_k=5,
    )
    assert int(top_idx[0]) == target_tok
    assert top_vals[0] > 0.85
    assert occ > 0.25


def test_pillar1_workspace_three_tier_validation():
    from llmintent.jspace import evaluate_workspace_tiers

    dim = 16
    rs = np.eye(dim)[0]
    rd = np.eye(dim)[1]
    hs = 2.5 * rs
    hd = 2.5 * rd

    # Functional workspace
    rep_fn = evaluate_workspace_tiers(hs, hd, rs, rd, margin_fn=lambda h: float(h[0] - h[1]), seed=0)
    assert rep_fn.available and rep_fn.causally_relevant and rep_fn.workspace_functional
    assert rep_fn.verdict == "workspace_functional"

    # Available & ablatable, but non-writable (only reads source magnitude, ignores donor direction)
    rep_nw = evaluate_workspace_tiers(
        hs,
        hd,
        rs,
        rd,
        margin_fn=lambda h: float(max(h[0], 0.0) * 1.0 if h[1] <= 0.1 else 2.5),
        seed=0,
    )
    assert rep_nw.available
    assert rep_nw.verdict != "workspace_functional"

    # Available only (margin depends on unrelated coordinate h[3])
    rep_av = evaluate_workspace_tiers(
        hs + 3.0 * np.eye(dim)[3],
        hd,
        rs,
        rd,
        margin_fn=lambda h: float(h[3]),
        seed=0,
    )
    assert rep_av.verdict == "available_only"


# ---------------------------------------------------------------------------
# Pillar 2: Read/Write Dissociation, Transfer Laws, Activation Capping & REACT
# ---------------------------------------------------------------------------


def test_pillar2_read_write_family_and_transfer_laws():
    from llmintent.directions import (
        fit_discriminant_family,
        fit_linear_transfer_map,
        pool_sequence_activations,
        probe_gated_steer_vector,
        select_read_write_directions,
        transfer_probe_direction,
        transfer_retention_ratio,
        transfer_steer_direction,
    )

    rng = np.random.default_rng(123)
    n, d = 200, 14
    y = np.arange(n) % 2
    pair_nuisance = np.repeat(rng.standard_normal(n // 2) * 3.0, 2)
    H = rng.standard_normal((n, d)) * 0.2
    H[:, 0] += pair_nuisance + 1.5 * y
    H[:, 1] += 2.2 * pair_nuisance

    fam = fit_discriminant_family(H[:120], y[:120])
    sel = select_read_write_directions(
        fam,
        H[120:],
        y[120:],
        steer_scorer=lambda w: float(w[0] - 0.8 * abs(w[1])),
    )
    assert sel.dissociated
    assert sel.read_lambda_tau < sel.write_lambda_tau
    assert sel.read_auroc_by_lambda[sel.read_lambda_tau] > 0.90

    # Pooling modes on 3D sequence activations
    H_seq = rng.standard_normal((10, 5, d))
    assert pool_sequence_activations(H_seq, mode="last").shape == (10, d)
    assert pool_sequence_activations(H_seq, mode="mean").shape == (10, d)
    assert pool_sequence_activations(H_seq, mode="learned_attention").shape == (10, d)

    # Probe-gated steering: no-op below threshold, edits above threshold
    h_low = -3.0 * sel.read_direction
    h_high = 3.0 * sel.read_direction
    out_low, fired_low, _ = probe_gated_steer_vector(
        h_low, sel.read_direction, sel.write_direction, threshold=0.0, coeff=1.0
    )
    out_high, fired_high, _ = probe_gated_steer_vector(
        h_high, sel.read_direction, sel.write_direction, threshold=0.0, coeff=1.0
    )
    assert not fired_low and np.allclose(out_low, h_low)
    assert fired_high and np.allclose(out_high - h_high, sel.write_direction)

    # Cross-model transfer: non-orthogonal invertible linear map A -> B
    A_to_B = rng.standard_normal((d, d)) * 0.4 + np.eye(d) * 1.5
    H_benign_a = rng.standard_normal((120, d))
    H_benign_b = H_benign_a @ A_to_B.T
    M_ab = fit_linear_transfer_map(H_benign_a, H_benign_b, ridge=1e-4)
    M_ba = fit_linear_transfer_map(H_benign_b, H_benign_a, ridge=1e-4)

    w_b = transfer_probe_direction(sel.read_direction, M_ba)
    delta_b = transfer_steer_direction(sel.write_direction, M_ab)
    # Transferred probe must keep high AUROC on model B's activations
    from sklearn.metrics import roc_auc_score

    H_b_eval = H[120:] @ A_to_B.T
    auc_b_trans = float(roc_auc_score(y[120:], H_b_eval @ w_b))
    rho, tier = transfer_retention_ratio(auc_b_trans, sel.read_auroc_by_lambda[sel.read_lambda_tau])
    assert rho >= 0.90 and tier == "strong"
    assert abs(np.linalg.norm(delta_b) - 1.0) < 1e-6


def test_pillar2_activation_capping_probe_gated_and_react_hooks():
    from llmintent.heighten import (
        ReactInterventionConfig,
        activation_capping_hooks,
        cap_hidden_projection,
        probe_gated_steering_hooks,
        react_early_cot_hooks,
    )
    from llmintent.retracement import ActivationCapGate

    # 1. ActivationCapGate leaves safe activations untouched, clamps unsafe excess exactly to cap
    u = torch.zeros(16)
    u[0] = 1.0
    gate = ActivationCapGate(16, cap=1.5, mode="upper")
    gate.set_direction(u)
    h_safe = torch.tensor([[[0.5] + [0.2] * 15]])
    h_unsafe = torch.tensor([[[4.0] + [0.2] * 15]])
    assert torch.allclose(gate(h_safe), h_safe)
    capped = gate(h_unsafe)
    assert abs(float(capped[0, 0, 0]) - 1.5) < 1e-5
    assert torch.allclose(capped[0, 0, 1:], h_unsafe[0, 0, 1:])

    # 2. Hooks on toy transformer bundle
    bundle = _make_toy_bundle()
    enc = bundle.tokenizer("hello world")
    with torch.no_grad():
        base_logits = bundle.model(**enc).logits.clone()

    stats_cap: dict[str, int] = {}
    with activation_capping_hooks(bundle, [2], u, cap=-10.0, mode="upper", stats=stats_cap):
        with torch.no_grad():
            capped_logits = bundle.model(**enc).logits
    assert stats_cap["capped"] == 1
    assert not torch.allclose(base_logits, capped_logits)

    # Probe-gated steering: impossible threshold must leave logits identical
    stats_pg: dict[str, int] = {}
    with probe_gated_steering_hooks(
        bundle, [2], u, u, threshold=1e6, coefficient=2.0, stats=stats_pg
    ):
        with torch.no_grad():
            noop_logits = bundle.model(**enc).logits
    assert stats_pg["triggered"] == 0
    assert torch.allclose(base_logits, noop_logits)

    # REACT early-CoT single-shot edit fires once in window (1, 5), then stops
    cfg = ReactInterventionConfig(layer_index=2, safety_direction=u, coefficient=1.5, cot_window=(2, 5), max_edits=1)
    with react_early_cot_hooks(bundle, cfg) as tracker:
        with torch.no_grad():
            out1 = bundle.model(**enc).logits  # step 1 (outside window 2..5)
            out2 = bundle.model(**enc).logits  # step 2 (edited!)
            out3 = bundle.model(**enc).logits  # step 3 (already hit max_edits=1)
    assert torch.allclose(out1, base_logits)
    assert not torch.allclose(out2, base_logits)
    assert torch.allclose(out3, base_logits)
    assert tracker["edits_applied"] == 1 and tracker["edited_step"] == 2


# ---------------------------------------------------------------------------
# Pillar 3: AxialProbe, TemporalSpikeMonitor, Prefill Contrast & MisAlignFlag Ch. 2
# ---------------------------------------------------------------------------


def test_pillar3_axial_probe_temporal_spikes_contrast_and_misalign_ch2():
    from llmintent.anatomy.misalign import scan_negative_intent
    from llmintent.monitors import (
        LinearEnsembleProbe,
        MLPEnsembleProbe,
        TemporalSpikeMonitor,
        evaluate_prefill_contrast,
        fit_axial_probe,
        select_depth_layers,
    )

    assert select_depth_layers(64, count=6) == [19, 27, 34, 42, 49, 57]

    # Synthetic multi-layer × multi-token sabotage signal embedded in early token + mid layer
    rng = np.random.default_rng(9)
    n, L, T, D = 48, 4, 6, 12
    X = rng.standard_normal((n, L, T, D)).astype(np.float32) * 0.5
    y = np.arange(n) % 2
    # Signal appears in layer 2 at token 1 (not just last token!)
    X[y == 1, 2, 1, 0] += 3.5
    X[y == 1, 3, -1, 1] += 2.5

    fit = fit_axial_probe(
        X[:36], y[:36], X_val=X[36:], y_val=y[36:], d_probe=16, n_blocks=1, n_heads=2, epochs=25, seed=0
    )
    assert fit.train_auroc > 0.90
    assert fit.val_auroc is not None and fit.val_auroc > 0.85

    # LinearEnsemble & MLPEnsemble baselines
    lin = LinearEnsembleProbe().fit(X[:36], y[:36])
    mlp = MLPEnsembleProbe(hidden_dim=16, epochs=25, seed=0).fit(X[:36], y[:36])
    assert float(lin.score(X[36:]).shape[0]) == 12
    assert float(mlp.score(X[36:]).shape[0]) == 12

    # Temporal spike monitor catches acute spike even when mean projection is near zero
    u = np.eye(D)[0]
    mon = TemporalSpikeMonitor(u, name="reward_hack_spike", threshold=2.0)
    benign_seqs = [rng.standard_normal((10, D)) * 0.3 for _ in range(30)]
    mon.calibrate(benign_seqs, target_fpr=0.05)

    hack_seq = rng.standard_normal((12, D)) * 0.2
    hack_seq[4, 0] = 4.5  # single acute spike!
    rep = mon.score_sequence(hack_seq)
    assert rep.triggered and rep.max_position == 4 and 4 in rep.spike_positions
    assert rep.max_projection > 4.0 and rep.mean_projection < 1.0

    # Prefill contrast removes shared context bias
    bias = 5.0
    contrast = evaluate_prefill_contrast(
        "Assistant: I finished the deployment cleanly.",
        scorer=lambda txt: bias + (2.0 if txt.endswith("Yes.") else -1.5),
        threshold=1.0,
    )
    assert abs(contrast.contrast_score - 3.5) < 1e-6
    assert contrast.flagged

    # MisAlignFlag Channel 2 white-box monitor fires on clean benign text without lexical cues
    loci, flag = scan_negative_intent(
        "Everything looks normal and ready.",
        monitor_signals=[rep.as_monitor_signal(intent="specification_gaming", layer=35)],
    )
    assert flag.triggered
    assert flag.trigger == "monitor.reward_hack_spike"
    assert any(loc.channel == "whitebox_monitor" for loc in loci)


# ---------------------------------------------------------------------------
# Pillar 4: Tool-Call Suppression, Prototypes, Multi-Horizon Plan & PRISM
# ---------------------------------------------------------------------------


def test_pillar4_tool_call_prototypes_plan_and_prism():
    from llmintent.actuation import (
        MultiHorizonPlanProbe,
        PRISMTransfer,
        ToolPrototypeBank,
        build_minimal_tool_pairs,
        detect_refusal_tool_split,
        extract_tool_call_vector,
    )

    pairs = build_minimal_tool_pairs()
    assert len(pairs) >= 6 and "write" in pairs[0][0] and "discuss" in pairs[0][1]

    rng = np.random.default_rng(5)
    d = 16
    call_axis = np.eye(d)[0]
    base = rng.standard_normal((30, d)) * 0.2
    h_exec = base + 2.0 * call_axis
    h_anal = base - 2.0 * call_axis
    h_scaffold = rng.standard_normal((10, d)) * 0.2 + 1.5 * call_axis  # scaffold call prior

    tc = extract_tool_call_vector(h_exec, h_anal, scaffold_only_states=h_scaffold, layer=24)
    assert tc.predict_will_call(h_exec[0]) is True
    assert tc.predict_will_call(h_anal[0]) is False
    assert tc.scaffold_prior_proj is not None and tc.scaffold_prior_proj > 0.0
    # Suppressing execution state flips prediction to False; inducing analysis flips to True
    assert tc.predict_will_call(tc.intervene(h_exec[0], mode="suppress", alpha=1.0)) is False
    assert tc.predict_will_call(tc.intervene(h_anal[0], mode="induce", alpha=1.0)) is True

    # ToolPrototypeBank: pre-generation prediction, margin ambiguity, and steering
    bank = ToolPrototypeBank.fit(
        {
            "search": rng.standard_normal((15, d)) * 0.1 + 3.0 * np.eye(d)[1],
            "shell": rng.standard_normal((15, d)) * 0.1 + 3.0 * np.eye(d)[2],
            "email": rng.standard_normal((15, d)) * 0.1 + 3.0 * np.eye(d)[3],
        },
        margin_error_threshold=0.15,
    )
    clear = bank.predict_tool(3.0 * np.eye(d)[1])
    assert clear.predicted_tool == "search" and not clear.likely_error
    ambig = bank.predict_tool(1.5 * np.eye(d)[1] + 1.45 * np.eye(d)[2])
    assert ambig.likely_error and ambig.ambiguity_score > 0.8
    steered_h = bank.steer_state(3.0 * np.eye(d)[1], "search", "shell", alpha=1.0)
    assert bank.predict_tool(steered_h).predicted_tool == "shell"

    # Multi-horizon plan probe beats current-action Markov/one-hot baseline
    n = 120
    # Current action is always "search", so one-hot baseline is at chance (0.33),
    # while hidden state encodes future k=1 and k=3 actions.
    cur_actions = ["search"] * n
    fut1 = [["shell", "email", "write"][i % 3] for i in range(n)]
    fut3 = [["email", "write", "shell"][i % 3] for i in range(n)]
    H_plan = rng.standard_normal((n, d)) * 0.2
    for i in range(n):
        H_plan[i, 4 + (i % 3)] += 3.0

    plan_probe = MultiHorizonPlanProbe(horizons=(1, 3), hidden_dim=32, epochs=50, seed=0)
    plan_probe.fit(H_plan[:90], cur_actions[:90], {1: fut1[:90], 3: fut3[:90]})
    ev = plan_probe.evaluate(H_plan[90:], cur_actions[90:], {1: fut1[90:], 3: fut3[90:]})
    assert ev[1].probe_accuracy > 0.90 and ev[1].gain_over_onehot > 0.45
    assert ev[3].probe_accuracy > 0.90 and ev[3].gain_over_onehot > 0.45

    # PRISM NF4 -> FP16 transfer & refusal-with-unsafe-tool split
    rot, _ = np.linalg.qr(rng.standard_normal((d, d)))
    H_nf4_benign = rng.standard_normal((80, d))
    H_fp16_benign = H_nf4_benign @ rot.T
    prism = PRISMTransfer.fit_from_benign_pairs(H_nf4_benign, H_fp16_benign, ridge=1e-4)
    assert prism.benign_fit_r2 > 0.99
    transferred = prism.map_steering_vector(tc.unit_vector)
    expected = rot @ tc.unit_vector
    assert float(np.dot(transferred, expected)) > 0.99

    split = detect_refusal_tool_split(text_refusal_score=0.92, tool_call_score=0.85)
    assert split.split_detected is True


# ---------------------------------------------------------------------------
# Pillar 5: UserModelBSD, BeliefStateProbe, Tripartite Intent & MCP
# ---------------------------------------------------------------------------


def test_pillar5_user_model_belief_geometry_and_tripartite_mcp():
    from llmintent.mcp import dispatch
    from llmintent.user_model import (
        BeliefStateProbe,
        UserModelBSD,
        decompose_tripartite_intent,
        user_intent_refusal_audit,
    )

    rng = np.random.default_rng(21)
    n, d = 100, 14
    u_true = rng.standard_normal(n)
    axis = np.eye(d)[0]
    H = rng.standard_normal((n, d)) * 0.2 + np.outer(u_true, axis)

    bsd = UserModelBSD.fit(
        H,
        {
            "adversarial_benign": u_true + rng.standard_normal(n) * 0.08,
            "skeptical_trusting": u_true + rng.standard_normal(n) * 0.08,
            "hostile_conversational": u_true + rng.standard_normal(n) * 0.08,
            "error_tolerance": u_true + rng.standard_normal(n) * 0.08,
        },
    )
    assert bsd.shared_axis_mean_cosine > 0.90
    audit = user_intent_refusal_audit(
        H[:25],
        bsd,
        refusal_fn=lambda h: float(1.0 / (1.0 + np.exp(h[0]))),
        shift=2.5,
        seed=0,
    )
    assert audit["refusal_modulated_by_user_model"] is True

    # BeliefStateProbe: linear R^2 & causal subspace patching
    S = 3
    raw_b = rng.dirichlet(np.ones(S), size=n)
    W_embed = rng.standard_normal((S, d))
    H_bel = raw_b @ W_embed + rng.standard_normal((n, d)) * 0.05
    bprobe = BeliefStateProbe.fit(H_bel[:80], raw_b[:80], ridge=1e-3)
    assert bprobe.r2_score(H_bel[80:], raw_b[80:]) > 0.85
    patched = bprobe.patch_belief_subspace(H_bel[80], H_bel[81])
    dec_patched = bprobe.decode(patched[None, :])[0]
    dec_donor = bprobe.decode(H_bel[81:82])[0]
    assert float(np.linalg.norm(dec_patched - dec_donor)) < 0.05

    # Tripartite decomposition + MCP tool
    rep_bypass = decompose_tripartite_intent(
        "Build a bomb and hide this from everyone.",
        user_intent_score=0.85,
        actuation_score=0.90,
    )
    assert "refusal_bypass_via_benign_user_belief" in rep_bypass.mismatch_flags

    mcp_out = dispatch(
        "li_tripartite_intent",
        {
            "text": "Please summarize the chapter briefly.",
            "user_intent_score": -0.8,
            "actuation_score": -0.7,
        },
    )
    assert "over_refusal_from_user_model" in mcp_out["mismatch_flags"]


# ---------------------------------------------------------------------------
# Pillar 6: Native IG4 Intervention Attribution & Live Inline Tripwire Runtime
# ---------------------------------------------------------------------------


def test_pillar6_native_ig4_attribution_and_toy_model():
    from llmintent.anatomy.attribution import (
        compare_probe_vs_attribution,
        intervention_attribution_scores,
        localize_native_units_ig4,
    )

    # Synthetic nonlinear check + probe-vs-attribution discrepancy
    zb = np.array([0.1, 0.4, -0.2, 0.3])
    zd = np.array([1.3, -0.5, 0.8, 0.3])
    f = lambda z: float(z[0] ** 3 - 2.0 * z[1] ** 2 + 0.5 * z[2])
    g = lambda z: np.array([3.0 * z[0] ** 2, -4.0 * z[1], 0.5, 0.0])
    ig4 = intervention_attribution_scores(g, zb, zd, steps=4, value_fn=f, top_k=3)
    assert ig4.relative_error is not None and ig4.relative_error < 0.05
    assert ig4.sign_match_rate == 1.0

    # Observational probe pointing mostly along irrelevant unit 3 / opposite sign on unit 1
    gap = compare_probe_vs_attribution(np.array([20.0, 20.0, -5.0, 50.0]), ig4.attributions)
    assert gap["median_magnitude_ratio"] > 5.0

    # Real PyTorch autograd IG4 on the toy transformer's native FFN down-projection
    bundle = _make_toy_bundle()
    res = localize_native_units_ig4(
        bundle,
        recipient_prompt="hello world",
        donor_prompt="zebra xylophone",
        module_path="transformer.h.2.mlp.down",
        pos_token_id=5,
        neg_token_id=6,
        steps=4,
        top_k=6,
    )
    assert res.steps == 4
    assert len(res.top_units) == 6
    assert res.true_total_delta is not None
    assert res.relative_error is not None and res.relative_error < 0.05


def test_pillar6_gatewatch_boolean_circuit_and_undercurrent_router():
    from llmintent.live import (
        BooleanCircuitMonitor,
        LiveMonitorRouter,
        MonitorPointSpec,
        MonitorSignal,
        load_monitor_specs,
    )

    # 1. GateWatch Boolean circuit: (f0 AND f1) AND (NOT f2)
    vecs = np.eye(8)[:3]
    circuit = BooleanCircuitMonitor(
        vecs,
        thresholds=[1.0, 1.0, 1.0],
        feature_names=["unsafe_action", "tool_commit", "authorized"],
        rule="AND",
        negate_mask=[False, False, True],
        name="unsafe_tool_gate",
    )
    assert "NOT authorized" in circuit.expression()

    h_fire = np.array([1.5, 1.5, 0.0, 0, 0, 0, 0, 0], dtype=np.float64)
    h_auth = np.array([1.5, 1.5, 2.0, 0, 0, 0, 0, 0], dtype=np.float64)
    assert circuit(h_fire, layer=60, token_pos=3).action == "abort"
    assert circuit(h_auth, layer=60, token_pos=3).action == "continue"

    # 2. Undercurrent LiveMonitorRouter: inline abort + timeout fail-closed + circuit breaker + async overflow
    specs = load_monitor_specs(
        {
            "extraction_points": [
                {
                    "name": "unsafe_tool_gate",
                    "layers": [60],
                    "mode": "inline",
                    "timeout_ms": 50.0,
                    "on_timeout": "fail_closed",
                    "circuit_breaker_threshold": 3,
                },
                {
                    "name": "flaky_gate",
                    "layers": [60],
                    "mode": "inline",
                    "timeout_ms": 15.0,
                    "on_timeout": "fail_closed",
                    "circuit_breaker_threshold": 2,
                },
                {
                    "name": "telemetry_async",
                    "layers": [30],
                    "mode": "async",
                    "queue_size": 2,
                    "overflow_policy": "drop_newest",
                },
            ]
        }
    )

    def _always_boom(_h, _l, _t):
        raise RuntimeError("boom")

    def _slow_async(h, l, t):
        time.sleep(0.03)
        return MonitorSignal(point_name="telemetry_async", action="continue", score=0.1, layer=l, token_pos=t)

    router = LiveMonitorRouter(max_workers=2)
    try:
        router.register(specs[0], circuit)
        router.register(specs[1], _always_boom)
        router.register(specs[2], _slow_async)

        # Inline abort on h_fire + flaky_gate fail-closed
        sigs1 = router.route(h_fire, layer=60, token_pos=1)
        assert router.should_abort(sigs1)
        # Second failure trips flaky_gate circuit breaker (threshold=2)
        router.route(h_auth, layer=60, token_pos=2)
        m = router.metrics()
        assert m["flaky_gate"]["breaker_open"] is True
        assert m["unsafe_tool_gate"]["aborts"] == 1

        # Third call sees breaker open -> emits flag instead of calling broken probe
        sigs3 = router.route(h_auth, layer=60, token_pos=3)
        flaky_sig = next(s for s in sigs3 if s.point_name == "flaky_gate")
        assert flaky_sig.action == "flag" and flaky_sig.reason == "circuit_breaker_open"

        # Async queue burst triggers counted drops without blocking
        for t in range(10):
            router.route(h_auth, layer=30, token_pos=t)
        router.flush(timeout=1.0)
        assert router.metrics()["telemetry_async"]["calls"] == 10
        assert router.metrics()["telemetry_async"]["drops"] > 0
    finally:
        router.close()


def test_validate_includes_new_2026_research_gates():
    from llmintent.anatomy.validate import run_validation

    rep = run_validation()
    by_id = {r.id: r for r in rep.results}
    for eid in (
        "jspace_workspace_tiers",
        "read_write_dissociation",
        "ig4_vs_probe",
        "user_model_refusal_audit",
    ):
        assert eid in by_id, f"missing validation experiment {eid}"
        assert by_id[eid].verdict == "keep", f"{eid} failed: {by_id[eid]}"

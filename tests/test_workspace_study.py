"""End-to-end workspace studies on a small deterministic causal model."""

import csv
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from torch import nn

from llmintent import (
    WorkspaceCase,
    WorkspaceConfig,
    load_workspace_cases,
    run_workspace_study,
    workspace_demo,
)
from llmintent.cli import main
from llmintent.models import ModelBundle

CASE = WorkspaceCase("first", "red", "A", "B", "a", "b", ("c",))
CONFIG = WorkspaceConfig(n_random_controls=19, n_bootstrap=200, batch_size=32)


class Tokens:
    all_special_ids = (15,)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [{"A": 0, "B": 1, "C": 2, "a": 0, "b": 1, "c": 2, "D": 3,
                 "E": 4, "F": 5, "Z": 15}[c] for c in text]


class Echo(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.lm_head = nn.Linear(16, 16, bias=False)
        self.lm_head.weight.data.copy_(torch.eye(16))
        self.calls = []
        self.drift = False

    def forward(self, input_ids, *, use_cache):
        self.calls.append(len(input_ids))
        x = 2.5 * nn.functional.one_hot(input_ids, num_classes=16).float()
        for layer in self.layers:
            x = layer(x)
        if self.drift and len(input_ids) > 1:
            x += 1
        return {"logits": self.lm_head(x)}


@pytest.fixture
def bundle():
    return ModelBundle("test", Tokens(), Echo(), torch.device("cpu"), True, 2)


def test_strict_demo_margins_match_while_donor_evidence_differs():
    run = workspace_demo()
    rows = {r["case_id"]: r["report"] for r in run["results"]}
    assert len(rows) == 6 and run["layers"][0]["cohort"] is None
    assert all(r["report"]["workspace_donor_confirmed"] == r["expected"] for r in run["results"])
    assert rows["Source suppression"]["donor_incremental_gain"] == rows["Signed write"]["donor_incremental_gain"]
    assert rows["Source suppression"]["donor_score_increment"] == 0
    assert rows["Donor blind"]["donor_incremental_gain"] == 0


def test_layers_and_groups_are_separate(bundle):
    cases = [
        CASE, replace(CASE, case_id="repeated"),
        replace(CASE, case_id="third", group_id="blue", source="D", donor="E"),
    ]
    run = run_workspace_study(bundle, cases, [1, 0], config=CONFIG)
    json.dumps(run, allow_nan=False)
    assert len(run["results"]) == 6
    assert [r["layer"] for r in run["layers"]] == [1, 0]
    for layer in run["layers"]:
        assert layer["n_groups"] == 2 and layer["n_pairs"] == 3
        assert layer["confirmed"] == 2
        assert layer["cohort"]["workspace_pass_fraction"] == 0.5
        assert layer["cohort"]["mean_donor_incremental_gain"] == 1.25
    first = run["results"][0]
    assert first["warnings"] and first["target_ids"] == [0, 1, 2]
    assert first["states"] == 82 and first["batches"] == 3
    assert first["replay_max_error"] == 0 and first["source_logits"] == [2.5, 0]
    assert "source" not in first and "donor" not in first


@pytest.mark.parametrize("changes,reason", [
    ({"donor_target": "ba"}, "one token"),
    ({"wrong_targets": ["b"]}, "distinct"),
    ({"wrong_targets": ["Z"]}, "special"),
    ({"donor": "a"}, "identically"),
    ({"group_id": "other"}, "group_id"),
])
def test_reject_bad_later_pair_before_first_forward(bundle, changes, reason):
    with pytest.raises(ValueError, match=reason):
        run_workspace_study(bundle, [CASE, replace(CASE, case_id="other", **changes)], [0])
    assert not bundle.model.calls


@pytest.mark.parametrize("layers", [[], [1, 1], [-1], [0, 2], [True]])
def test_reject_bad_layers_before_capture(bundle, layers):
    with pytest.raises(ValueError, match="block indices"):
        run_workspace_study(bundle, [CASE], layers)
    assert not bundle.model.calls


@pytest.mark.parametrize("kwargs", [
    {"n_bootstrap": 199}, {"n_random_controls": 5}, {"swap_margin": np.inf},
    {"avail_floor": np.nan}, {"alpha": 0}, {"batch_size": 0}, {"position": True}, {"seed": -1},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        WorkspaceConfig(**kwargs)


def test_reject_missing_controls_and_duplicate_cases(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(dict(asdict(CASE), wrong_targets=[])))
    with pytest.raises(ValueError, match="wrong target"):
        load_workspace_cases(path)
    path.write_text((json.dumps(asdict(CASE)) + "\n") * 2)
    with pytest.raises(ValueError, match="unique"):
        load_workspace_cases(path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="line 1"):
        load_workspace_cases(path)


def test_resume_after_failure_validates_capture_and_configuration(bundle, tmp_path):
    def interrupt(_):
        raise RuntimeError("interrupted")

    kwargs = {"config": CONFIG, "checkpoint_dir": tmp_path}
    with pytest.raises(RuntimeError, match="interrupted"):
        run_workspace_study(bundle, [CASE], [0, 1], on_result=interrupt, **kwargs)
    assert len(list(tmp_path.glob("*.json"))) == 1 and bundle.model.training
    bundle.model.calls.clear()
    complete = run_workspace_study(bundle, [CASE], [0, 1], resume=True, **kwargs)
    assert bundle.model.calls == [1, 1, 1, 1, 32, 32, 18]
    fresh = run_workspace_study(bundle, [CASE], [0, 1], config=CONFIG)
    assert json.dumps(complete) == json.dumps(fresh)
    with pytest.raises(ValueError, match="mismatch"):
        run_workspace_study(bundle, [CASE], [0, 1], config=replace(CONFIG, seed=1),
                            checkpoint_dir=tmp_path, resume=True)
    for path in tmp_path.glob("*.json"):
        payload = json.loads(path.read_text())
        payload["row"]["report"]["workspace_donor_confirmed"] = False
        path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="mismatch"):
        run_workspace_study(bundle, [CASE], [0, 1], resume=True, **kwargs)


def test_drift_blocks_results(bundle, tmp_path):
    bundle.model.drift = True
    with pytest.raises(ValueError, match="drift"):
        run_workspace_study(bundle, [CASE], [0], config=CONFIG, checkpoint_dir=tmp_path)
    assert not list(tmp_path.glob("*.json")) and bundle.model.training


def test_cli_run_with_external_directions_and_rebuild(bundle, tmp_path, monkeypatch, capsys):
    def load(*args, **kwargs):
        assert kwargs["causal"] and not kwargs["trust_remote_code"]
        return bundle

    monkeypatch.setattr("llmintent.models.load_model_bundle", load)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(dict(asdict(CASE), case_id="=1+1")))
    bank = tmp_path / "bank.npz"
    np.savez(bank, **{f"layer_1_token_{i}": v for i, v in enumerate(np.eye(16)[:3])})
    args = ["workspace", "run", "--model", "demo", "--cases", str(cases),
            "--layers", "1", "--output-dir", str(tmp_path), "--readouts", str(bank)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["confirmed"] == 1
    saved = tmp_path / "workspace.json"
    run = json.loads(saved.read_text())
    assert run["layers"][0]["cohort"] is None and run["readout"].startswith("Supplied")
    with (tmp_path / "workspace.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert row["case_id"] == "'=1+1" and row["workspace_donor_confirmed"] == "True"
    regenerated = tmp_path / "regenerated"
    assert main(["workspace", "report", str(saved), "--output-dir", str(regenerated)]) == 0
    for name in ("workspace.csv", "workspace.html"):
        assert (tmp_path / name).read_bytes() == (regenerated / name).read_bytes()
    assert not (regenerated / "workspace.json").exists()


def test_cli_demo_matches_and_rejects_invalid_controls(tmp_path, capsys):
    assert main(["workspace", "demo", "--output-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["mismatches"] == []
    with pytest.raises(SystemExit) as exc:
        main(["workspace", "demo", "--output-dir", str(tmp_path), "--controls", "5"])
    assert exc.value.code == 2 and "enough controls" in capsys.readouterr().err


def test_resume_recomputes_only_a_changed_capture(bundle, tmp_path):
    kwargs = {"config": CONFIG, "checkpoint_dir": tmp_path}
    run_workspace_study(bundle, [CASE], [0, 1], **kwargs)
    bundle.model.calls.clear()
    # Perturb only the baseline for the first capture. The next pair is reusable.
    hook = bundle.model.layers[0].register_forward_hook(
        lambda _, __, out: out + 0.0001 if len(bundle.model.calls) == 1 else out
    )
    try:
        run = run_workspace_study(bundle, [CASE], [0, 1], resume=True, **kwargs)
    finally:
        hook.remove()
    assert bundle.model.calls == [1, 1, 32, 32, 18, 1, 1]
    # Replay writes the freshly captured residual, so its own logits match.
    # Verify the new capture replaced the old row even though replay was exact.
    assert run["results"][0]["source_logits"] == pytest.approx([2.5001, 0.0001])
    assert run["results"][1]["source_logits"] == [2.5, 0.0]
    assert all(r["replay_max_error"] == 0 for r in run["results"])

"""The standalone report preserves the distinction between relative and strict evidence."""

import json

import numpy as np
import pytest

from llmintent.jspace.workspace_eval import (
    evaluate_workspace_tiers,
    summarize_workspace_cohort,
)
from llmintent.jspace.workspace_report import render_workspace_html


def _run(synthetic=False):
    source, donor, wrong = np.eye(16)[:3]
    settings = {
        "n_random_controls": 99,
        "n_bootstrap": 200,
        "alpha": 0.05,
        "seed": 0,
        "avail_floor": 0.18,
        "swap_margin": 0.1,
        "ablation_margin": 0.05,
    }
    reports, results = [], []
    for idx, fn in enumerate((lambda h: h[1], lambda h: 0)):
        # The margin is identical, but only the first donor score changes.
        r = evaluate_workspace_tiers(
            2.5 * source,
            2.5 * donor,
            source,
            donor,
            lambda h: h[0] - h[1],
            donor_score_fn=fn,
            negative_donor_readouts=[wrong],
            **settings,
        )
        reports.append(r)
        row = {
            "case_id": f"pair-{idx}",
            "group_id": str(idx),
            "layer": 4,
            "report": r.to_dict(),
            "states": 402,
            "batches": 26,
            "warnings": [],
        }
        if synthetic:
            row["expected"] = idx == 0
        results.append(row)
    cohort = None if synthetic else summarize_workspace_cohort(reports, n_bootstrap=200)
    return {
        "schema_version": 1,
        "kind": "synthetic" if synthetic else "model",
        "model": "example",
        "config": dict(**settings, batch_size=16, position=-1),
        "readout": "fixed",
        "layers": [
            {"layer": 4, "n_pairs": 2, "n_groups": 2, "confirmed": 1, "cohort": cohort}
        ],
        "results": results,
    }


def test_model_run_includes_group_and_pair_diagnostics():
    run = _run()
    run["results"][0].update(replay_max_error=0.025, target_ids=[7, 3, 2])
    html = render_workspace_html(json.loads(json.dumps(run)))
    assert "intact replay" in html and "0.025" in html and "7, 3, 2" in html
    assert "1 / 2" in html and "50.0%" in html and "[0.0%, 100.0%]" in html
    assert "95% confidence intervals" in html and "Readout fixed" in html
    assert html.count("<details>") == 2 and 'href="#layer-4"' in html
    assert "absolute donor score" in html and "Tail rank" in html
    assert "Joint gain" in html and "Incremental" in html and "Donor Δ" in html
    assert html.count(">Confirmed</span>") == html.count(">Unconfirmed</span>") == 1
    run["layers"][0]["cohort"] = None
    assert "50.0%" not in render_workspace_html(run)


def test_synthetic_report_counts_only_strict_confirmations():
    run = _run(synthetic=True)
    run["results"][1]["report"]["workspace_functional"] = True
    html = render_workspace_html(run)
    assert "Synthetic controls" in html and "Group pass rate" not in html
    assert "1 / 2" in html and "2 / 2" in html and "Unexpected outcome" not in html
    run["results"][0]["expected"] = False
    assert "Unexpected outcome" in render_workspace_html(run)


def test_untrusted_fields_are_escaped_and_no_scripts_are_used():
    run = _run()
    payload = '</span><script>alert("untrusted")</script>'
    run.update(model=payload, readout=payload)
    run["results"][0].update(case_id=payload, group_id=payload, warnings=[payload])
    run["results"][0]["report"]["failed_checks"].append(payload)
    html = render_workspace_html(run)
    assert "<script" not in html and html.count("&lt;script&gt;") == 6
    assert 'src="' not in html and "https://" not in html
    run["schema_version"] = 100
    with pytest.raises(ValueError, match="Unsupported workspace"):
        render_workspace_html(run)

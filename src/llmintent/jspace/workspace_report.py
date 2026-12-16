"""Self-contained, script-free HTML for a workspace experiment."""

from __future__ import annotations

from collections import defaultdict
from html import escape

_STYLE = """
*{box-sizing:border-box}
:root{--ink:#152e39;--sub:#526874;--line:#d6e0e2;--pos:#077569;--neg:#a94b24}
body{margin:0;background:#f6f8f8;color:var(--ink);font:15px/1.5 system-ui,sans-serif;
     font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1120px;margin:auto;padding:32px 4% 68px}
header,h2{display:flex;align-items:center;justify-content:space-between;gap:12px}
header{font-weight:700;letter-spacing:.08em;border-bottom:2px solid;padding-bottom:14px}
header span{font-size:12px;color:var(--pos);text-transform:uppercase}
h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.04em;margin:22px 0 0;line-height:1.15}
h2{font-size:19px;letter-spacing:-.02em;margin:28px 0 8px}
p{color:var(--sub);margin:6px 0 12px}
strong,b{color:var(--ink)} a{color:var(--pos);text-underline-offset:3px}
h2 a,small,.sub,.labels,th{font-size:13px;color:var(--sub);font-weight:500;letter-spacing:0}
.box{border:1px solid var(--line);border-radius:10px;background:white;overflow:auto}
table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}
td,th{padding:10px 16px}td:first-child,th:first-child{text-align:left}
th{background:#eff4f4}
td,details+details,.inside{border-top:1px solid var(--line)}
.grid{display:grid;align-items:center;text-align:right;gap:12px;padding:12px 16px;
      grid-template-columns:minmax(150px,1.85fr) repeat(3,minmax(86px,1fr)) 128px}
.grid>:first-child{text-align:left}
.labels{background:#eff4f4;padding-block:9px}
summary{cursor:pointer;list-style:none}
summary::-webkit-details-marker{display:none}
summary:hover,details[open] summary,tbody tr:hover{background:#f2f9f8}
summary:focus-visible{outline:2px solid var(--pos);outline-offset:-3px}
.name{display:flex;align-items:center;gap:10px;font-weight:600}
.name small{display:block;color:var(--neg)}
.name:before{content:'+';color:var(--pos);font-size:18px}
details[open] .name:before{content:'−'}
.track{display:block;position:relative;height:5px;background:#edf1f3;margin-top:4px}
.track:after{content:'';position:absolute;left:50%;top:-2px;height:9px;border-left:1px solid #839299}
i{display:block;position:absolute;height:100%;background:var(--pos)}
.negative{background:var(--neg)}
.status{justify-self:end;border-radius:5px;background:#edf1f3;color:#415966;
        font-size:13px;font-weight:600;padding:4px 9px}
.yes{color:#005649;background:#d8f5eb}
.inside{padding:10px 16px 4px 42px;font-size:14px}
.inside td,.inside th{padding:7px 10px}
.inside div{overflow:auto}
.fail{color:var(--neg)}.mobile{display:none}
footer{border-top:1px solid var(--line);margin-top:26px;padding-top:12px}
@media(max-width:760px){
 main{padding:18px 3.5% 34px}
 .grid{grid-template-columns:repeat(3,minmax(0,1fr));font-size:14px;gap:9px;padding:12px}
 .name{grid-column:1/3}.status{grid-row:1;grid-column:3;font-size:12px;text-align:center}
 .labels{display:none}.mobile{display:block;font-size:12px;color:var(--sub)}
 .inside{padding:6px 12px}.box td,.box th{padding:8px 10px}
 .overview table,.overview tbody,.overview tr{display:block}
 .overview thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
 .overview td{display:flex;justify-content:space-between;gap:6px;white-space:normal;
    flex-wrap:wrap;align-items:baseline;border-top:none}
 .overview td:before{content:attr(data-label);font-size:12px;color:var(--sub);margin-right:auto}
 .overview td:first-child{background:#eff4f4;font-weight:600}
 .overview td:first-child:before{display:none}
 .overview td:first-child a{padding:3px 0}
 .overview td small{display:inline-block}
}
@media print{body{background:white}main{padding:0}.box{overflow:visible}details{break-inside:avoid}}
"""

_GAINS = (
    ("Joint gain", "write_swap_gain"),
    ("Incremental", "donor_incremental_gain"),
    ("Donor Δ", "donor_score_increment"),
)


def _num(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4g}" if value else "0"


def _bar(label: str, value: float | None, scale: float) -> str:
    """Scale each side independently of the viewport. All three columns share zero."""
    delta = 50 * (float(value or 0) / scale) if scale else 0
    color = "negative" if delta < 0 else ""
    return (
        f'<span><span class="mobile">{label}</span>{_num(value)}'
        f'<span class="track" aria-hidden="true"><i class="{color}" '
        f'style="left:{50 + min(delta, 0):.5g}%;width:{abs(delta):.5g}%"></i></span></span>'
    )


_DEMO_LABELS = ("Layer", "Available", "Passed ablation", "Confirmed / pairs", "Matched expectations")
_MODEL_LABELS = ("Layer", "Groups", "Confirmed / pairs", "Group pass rate [CI]", "Mean incremental gain [CI]")


def _layer_row(layer: dict, cases: list[dict], synthetic: bool) -> str:
    idx = int(layer["layer"])
    confirmed = sum(bool(c["report"]["workspace_donor_confirmed"]) for c in cases)
    cells = [f'<a href="#layer-{idx}">Layer {idx}</a>']
    labels = _DEMO_LABELS if synthetic else _MODEL_LABELS
    if synthetic:
        available = sum(bool(c["report"]["available"]) for c in cases)
        causal = sum(
            bool(c["report"]["available"] and c["report"]["causally_relevant"]) for c in cases
        )
        expected = [c for c in cases if "expected" in c]
        matches = sum(
            c["report"]["workspace_donor_confirmed"] == c["expected"] for c in expected
        )
        accuracy = f"{matches} / {len(expected)}" if expected else "—"
        cells.extend((str(available), str(causal), f"{confirmed} / {len(cases)}", f"<b>{accuracy}</b>"))
    else:
        cells.extend((str(int(layer["n_groups"])), f"<b>{confirmed} / {len(cases)}</b>"))
        cohort = layer["cohort"]
        for metric, fmt in (("workspace_pass_fraction", ".1%"), ("mean_donor_incremental_gain", ".4g")):
            if cohort is None:
                cells.append("—")
                continue
            low, high = cohort[metric + "_ci"]
            cells.append(
                f"{float(cohort[metric]):{fmt}} "
                f"<small>[{float(low):{fmt}}, {float(high):{fmt}}]</small>"
            )
    return "<tr>" + "".join(
        f'<td data-label="{label}">{cell}</td>' for label, cell in zip(labels, cells, strict=True)
    ) + "</tr>"


def _controls(report: dict) -> str:
    rows = []
    for label, key in (
        ("Ablation", "matched_ablation_controls"),
        ("Incremental gain", "matched_donor_controls"),
        ("Donor score", "donor_score_controls"),
    ):
        ref = report.get(key)
        if ref:
            lo, hi = ref["excess_mean_ci"]
            rows.append(
                f"<tr><td>{label}</td><td>{_num(ref['mean'])}</td>"
                f"<td>{_num(ref['observed_minus_mean'])} <small>[{_num(lo)}, {_num(hi)}]</small></td>"
                f"<td>{_num(ref['tail_probability'])}</td></tr>"
            )
    if not rows:
        return ""
    return (
        "<div><table><thead><tr><th>Matched controls</th><th>Mean</th>"
        "<th>Excess [CI]</th><th>Tail rank</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _case(row: dict, scale: float) -> str:
    r = row["report"]
    status = '<span class="status">Unconfirmed</span>'
    if r["workspace_donor_confirmed"]:
        status = '<span class="status yes">Confirmed</span>'
    gains = "".join(_bar(label, r.get(key), scale) for label, key in _GAINS)
    failures = ", ".join(escape(str(k).replace("_", " ")) for k in r["failed_checks"])
    failed = (
        f'<p class="fail"><b>Failed checks</b> · {failures}</p>' if failures else ""
    )
    wrong = ", ".join(map(_num, r.get("wrong_donor_gains", ()))) or "none supplied"
    notices = [escape(str(w)) for w in row.get("warnings", ())]
    expected = ""
    if "expected" in row:
        expected = " · Expected " + (
            "confirmation" if row["expected"] else "no confirmation"
        )
        if row["expected"] != r["workspace_donor_confirmed"]:
            notices.insert(0, "Unexpected outcome")
    warning = "".join(f"<small>{w}</small>" for w in notices)
    replay = ""
    if "replay_max_error" in row:
        replay = (
            f'<p>Maximum logit change on intact replay <b>{_num(row["replay_max_error"])}</b>'
        )
        if row.get("target_ids"):
            targets = ", ".join(str(int(t)) for t in row["target_ids"])
            replay += f" · Target IDs in source, donor and control order <b>{targets}</b>"
        replay += "</p>"
    return f"""
<details><summary class="grid"><span class="name"><span>{escape(str(row["case_id"]))}{warning}</span></span>
{gains}{status}</summary><div class="inside">
<p><b>Group {escape(str(row["group_id"]))}</b> · {int(row["states"]):,} states · {int(row["batches"]):,} batches{expected}</p>
{failed}{replay}
<p>Source availability <b>{_num(r["availability_score"])}</b> · Donor availability <b>{_num(r.get("donor_availability_score"))}</b>
 · Ablation drop <b>{_num(r["ablation_drop"])}</b>
 · Reversed gain <b>{_num(r.get("reversed_donor_gain"))}</b> · Wrong donor gains <b>{wrong}</b></p>
{_controls(r)}
<p class="sub">Excess compares the observed effect with the matched control mean.
Intervals and tail ranks describe control draws for this pair only.</p>
</div></details>"""


def render_workspace_html(run: dict) -> str:
    """Render a serialized workspace run. Only explicit donor confirmations count."""
    if run["schema_version"] != 1 or run["kind"] not in ("synthetic", "model"):
        raise ValueError("Unsupported workspace run")
    cfg = run["config"]
    synthetic = run["kind"] == "synthetic"
    kind = "Synthetic controls" if synthetic else "Model run"
    by_layer = defaultdict(list)
    for row in run["results"]:
        by_layer[int(row["layer"])].append(row)
    layer_rows, sections = [], []
    labels = "".join(f"<span>{label}</span>" for label, _ in _GAINS)
    for layer in run["layers"]:
        idx = int(layer["layer"])
        cases = by_layer[idx]
        layer_rows.append(_layer_row(layer, cases, synthetic))
        scale = max(
            (abs(float(c["report"].get(k) or 0)) for c in cases for _, k in _GAINS),
            default=0,
        )
        sections.append(
            f'<h2 id="layer-{idx}">Layer {idx}<a href="#summary">Back to summary</a></h2>'
            f'<div class="box"><div class="grid labels"><span>Case</span>{labels}<span>Donor write</span></div>'
            + "".join(_case(c, scale) for c in cases)
            + "</div>"
        )
    level = 100 * (1 - float(cfg["alpha"]))
    readout = ""
    if synthetic:
        headings = _DEMO_LABELS
        note = "Synthetic fixtures test the scoring rules. They provide no evidence about a trained model."
    else:
        headings = _MODEL_LABELS
        if run.get("readout"):
            readout = f" · Readout {escape(str(run['readout']))}"
        note = (
            f"Group means weight each prompt group equally. Brackets show {level:.4g}% "
            "confidence intervals from resampling groups. Estimates require at least two groups. "
            "Small samples or uniform outcomes can give misleadingly narrow intervals. "
            "Layer comparisons are exploratory."
        )
    columns = "".join(f"<th>{label}</th>" for label in headings)
    outcome = ""
    if not synthetic:
        results = run["results"]
        passed = sum(row["report"]["workspace_donor_confirmed"] for row in results)
        available = sum(row["report"]["available"] for row in results)
        outcome = (
            f"<p><b>{passed} of {len(results)} pair and block combinations confirmed.</b> "
            f"The source readout met the availability floor in {available} of {len(results)}.</p>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>LLMIntent · Donor write validation</title><style>{_STYLE}</style></head>
<body><main><header>LLMIntent<span>J-space &nbsp; / &nbsp; {kind}</span></header>
<h1>Donor write validation</h1>
<p><strong>{escape(str(run["model"]))}</strong>{readout} · {int(cfg["n_random_controls"]):,} controls per comparison
 · {int(cfg["n_bootstrap"]):,} bootstrap draws · Seed {int(cfg["seed"])}</p>
<h2 id="summary">Layer summary</h2>
{outcome}
<div class="box overview"><table><thead><tr>{columns}</tr></thead>
<tbody>{"".join(layer_rows)}</tbody></table></div>
<p class="sub">{note}</p>
<h2>Pair diagnostics</h2>
<p><b>Joint gain</b> measures the drop in the source–donor margin after removing the source and writing the donor.
<b>Incremental</b> isolates the additional drop after ablation. <b>Donor Δ</b> measures the donor score increase
from that same ablated state. Confirmation requires both effects to pass the controls.</p>
<p class="sub">Expand a case to inspect its controls. Bars share a scale within each layer and start at zero in the center.</p>
{"".join(sections)}
<footer class="sub">Position {int(cfg["position"])} · Batch size {int(cfg["batch_size"])} · α {_num(cfg["alpha"])}
 · Availability floor {_num(cfg["avail_floor"])} · Ablation margin {_num(cfg["ablation_margin"])}
 · Write margin {_num(cfg["swap_margin"])}</footer></main></body></html>"""


__all__ = ["render_workspace_html"]

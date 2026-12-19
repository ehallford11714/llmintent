"""Visualization of internal logits and semantic family mass."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from llmintent.internal_logits import InternalLogitReport, demo_logit_stack, interpret_logit_stack
from llmintent.viz.backend import new_figure, save_figure


def _family_matrix(report: InternalLogitReport) -> tuple[list[str], np.ndarray]:
    families = list(report.layers[0].family_mass) if report.layers else []
    mat = np.array([[row.family_mass.get(f, 0.0) for f in families] for row in report.layers], dtype=np.float64)
    return families, mat


def save_logit_heatmap(
    report: InternalLogitReport,
    path: str,
    *,
    title: str = "Internal logit family mass by layer",
) -> str:
    families, mat = _family_matrix(report)
    fig, ax = new_figure(figsize=(10, 5))
    im = ax.imshow(mat.T, aspect="auto", interpolation="nearest")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Semantic family")
    ax.set_yticks(range(len(families)))
    ax.set_yticklabels(families)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Softmax mass")
    return save_figure(fig, path)


def save_rank_trajectories(
    report: InternalLogitReport,
    path: str,
    *,
    title: str = "Tracked token rank across layers",
) -> str:
    fig, ax = new_figure(figsize=(10, 5))
    for token, ranks in report.tracked_ranks.items():
        if ranks:
            ax.plot(range(len(ranks)), ranks, marker="o", label=token)
    ax.invert_yaxis()
    ax.set_xlabel("Layer")
    ax.set_ylabel("Rank (1 = top)")
    ax.set_title(title)
    if report.tracked_ranks:
        ax.legend()
    return save_figure(fig, path)


def save_logit_curves(
    report: InternalLogitReport,
    path: str,
    *,
    title: str = "Internal logit entropy, margin, and KL to final",
) -> str:
    fig, ax = new_figure(figsize=(10, 5))
    layers = [row.layer for row in report.layers]
    ax.plot(layers, [row.entropy for row in report.layers], marker="o", label="Entropy (nats)")
    ax.plot(layers, [row.margin for row in report.layers], marker="s", label="Top-1 minus top-2 probability")
    ax.plot(layers, [row.kl_to_final for row in report.layers], marker="^", label="KL to final layer (nats)")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend()
    return save_figure(fig, path)


def render_logit_html(report: InternalLogitReport, path: str) -> str:
    """Write a self-contained HTML report of internal-logit semantics."""
    rows = []
    for layer in report.layers:
        tokens = ", ".join(
            f"{tok} ({prob:.2f}, {fam})"
            for tok, prob, fam in zip(layer.top_tokens, layer.top_probs, layer.top_families)
        )
        rows.append(
            "<tr>"
            f"<td>{layer.layer}</td>"
            f"<td>{layer.entropy:.3f}</td>"
            f"<td>{layer.margin:.3f}</td>"
            f"<td>{layer.kl_to_final:.3f}</td>"
            f"<td>{'yes' if layer.agrees_with_final else 'no'}</td>"
            f"<td>{tokens}</td>"
            "</tr>"
        )
    emergence = "".join(
        f"<li><code>{tok}</code>: {('layer ' + str(layer)) if layer is not None else 'not emerged'}</li>"
        for tok, layer in report.emergence.items()
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Internal logit semantics</title>
  <style>
    body {{ font-family: sans-serif; margin: 24px; color: #1b1b1b; background: #fafafa; }}
    table {{ border-collapse: collapse; width: 100%; background: white; }}
    th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; vertical-align: top; }}
    th {{ background: #f0f0f0; }}
    .note {{ color: #444; max-width: 70ch; }}
  </style>
</head>
<body>
  <h1>Internal logit semantics</h1>
  <p class="note">Final readout token: <strong>{report.final_token}</strong>.
  Internal logits are an unembedding correlate, not a verbalized thought.</p>
  <h2>Emergence</h2>
  <ul>{emergence}</ul>
  <h2>Layer readouts</h2>
  <table>
    <thead>
      <tr><th>Layer</th><th>Entropy</th><th>Margin</th><th>KL to final</th><th>Agrees with final</th><th>Top tokens</th></tr>
    </thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
</body>
</html>
"""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf-8")
    return str(dest)


def render_demo_logit_viz(output_dir: str = "llmintent_viz") -> dict[str, str]:
    logits, vocab = demo_logit_stack()
    report = interpret_logit_stack(logits, vocab, track=["wet", "because", "dark"])
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return {
        "heatmap": save_logit_heatmap(report, str(out / "logit_family_heatmap.png")),
        "ranks": save_rank_trajectories(report, str(out / "logit_rank_trajectories.png")),
        "curves": save_logit_curves(report, str(out / "logit_curves.png")),
        "html": render_logit_html(report, str(out / "internal_logits.html")),
    }

"""Command-line entry points and file exports for workspace diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import fields
from io import StringIO
from pathlib import Path

from llmintent.jspace.workspace_files import atomic_text
from llmintent.jspace.workspace_report import render_workspace_html
from llmintent.jspace.workspace_study import (
    WorkspaceConfig,
    load_workspace_cases,
    run_workspace_study,
    workspace_demo,
)


def add_workspace_parsers(sub):
    validate = sub.add_parser("validate", help="Run the anatomy validation battery")
    validate.add_argument("--model", help="Optional checkpoint for weight and steering checks")
    validate.add_argument("--format", choices=("json", "markdown"), default="markdown")
    ws = sub.add_parser("workspace", help="Test donor-specific writes at selected block outputs")
    commands = ws.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("demo", help="Check six synthetic controls without downloading weights")
    run = commands.add_parser("run", help="Evaluate paired prompts on a causal LM")
    report = commands.add_parser("report", help="Rebuild CSV and HTML from a saved run")
    report.add_argument("input", type=Path, help="Saved workspace.json")
    for p in (demo, run, report):
        p.add_argument("--output-dir", type=Path, required=True, help="Directory for workspace.* reports")
    for p in (demo, run):
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--controls", dest="n_random_controls", type=int, default=99)
        p.add_argument("--bootstrap", dest="n_bootstrap", type=int, default=1000)
        p.add_argument("--batch-size", type=int, default=16)
        p.add_argument("--alpha", type=float, default=0.05)
    run.add_argument("--model", required=True, help="HF checkpoint, local directory or suite key")
    run.add_argument("--device", help="Torch device, e.g. cpu or cuda")
    run.add_argument("--load-in-4bit", action="store_true", help="Use the suite's NF4 loader")
    run.add_argument("--cases", type=Path, required=True, help="One JSON object per line")
    run.add_argument("--layers", type=int, nargs="+", required=True, help="Zero-based block indices")
    run.add_argument("--position", type=int, default=-1, help="Token to edit, relative to each prompt")
    run.add_argument("--readouts", type=Path, help="Frozen NPZ directions keyed by layer_<n>_token_<id>")
    run.add_argument("--avail-floor", type=float, default=0.18)
    run.add_argument("--ablation-margin", type=float, default=0.05)
    run.add_argument("--swap-margin", type=float, default=0.10)
    run.add_argument("--resume", action="store_true", help="Reuse matching completed pairs after interruption")


def _safe_cell(value):
    # CSV quotes alone do not prevent spreadsheets interpreting cells as formulas.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _csv(run):
    out = StringIO(newline="")
    table = csv.writer(out)
    meta = ("case_id", "group_id", "layer", "states", "batches", "replay_max_error")
    metrics = (
        "verdict", "workspace_donor_confirmed", "relative_write_supported", "availability_score",
        "donor_availability_score", "ablation_drop", "write_swap_gain", "donor_incremental_gain",
        "donor_score_increment", "reversed_donor_gain", "margin_flipped",
    )
    table.writerow((*meta, *metrics, "donor_tail_rank", "score_tail_rank", "failed_checks", "warnings"))
    for row in run["results"]:
        r = row["report"]
        table.writerow([
            *(_safe_cell(row.get(k)) for k in meta),
            *(_safe_cell(r.get(k)) for k in metrics),
            (r["matched_donor_controls"] or {}).get("tail_probability"),
            (r["donor_score_controls"] or {}).get("tail_probability"),
            _safe_cell(" | ".join(r["failed_checks"])), _safe_cell(" | ".join(row["warnings"])),
        ])
    return out.getvalue()


def save_workspace_run(run, output_dir, *, include_json=True):
    """Save complete reports. Validate finite numbers before writing any files."""
    directory = Path(output_dir)
    serialized = json.dumps(run, indent=2, allow_nan=False) + "\n"
    files = {"workspace.html": render_workspace_html(run), "workspace.csv": _csv(run)}
    if include_json:
        files["workspace.json"] = serialized
    directory.mkdir(exist_ok=True, parents=True)
    for name, text in files.items():
        atomic_text(directory / name, text)
    return [str(directory / name) for name in files]


def _model_run(args, config):
    from contextlib import ExitStack

    import numpy as np

    from llmintent.models import load_model_bundle
    from llmintent.suite import resolve_model_id

    cases = load_workspace_cases(args.cases)
    # A Windows drive letter must not be parsed as a suite family.
    name = args.model if Path(args.model).is_dir() else resolve_model_id(model=args.model)
    with ExitStack() as stack:
        readouts = None
        if args.readouts is not None:
            data = np.load(args.readouts, allow_pickle=False)
            if not isinstance(data, np.lib.npyio.NpzFile):
                raise ValueError("readouts must be a .npz archive")
            readouts = stack.enter_context(data)
        bundle = load_model_bundle(
            name, causal=True, device=args.device, trust_remote_code=False,
            load_in_4bit=args.load_in_4bit,
        )
        return run_workspace_study(
            bundle, cases, args.layers, config=config, readouts=readouts,
            checkpoint_dir=args.output_dir / ".workspace", resume=args.resume,
            on_result=lambda row: print(
                f"Block {row['layer']} · {row['case_id']} · {row['report']['verdict']}",
                file=sys.stderr,
            ),
        )


def handle_workspace_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.command == "validate":
        from llmintent.anatomy.validate import run_validation

        report = run_validation(model=args.model)
        print(json.dumps(report.to_dict(), indent=2) if args.format == "json" else report.to_markdown())
        return int(bool(report.killed))

    try:
        if args.action == "report":
            run = json.loads(args.input.read_text(encoding="utf-8"))
        else:
            config = WorkspaceConfig(**{
                f.name: getattr(args, f.name) for f in fields(WorkspaceConfig) if hasattr(args, f.name)
            })
            run = workspace_demo(config) if args.action == "demo" else _model_run(args, config)
        paths = save_workspace_run(run, args.output_dir, include_json=args.action != "report")
        summary = {
            "kind": run["kind"], "model": run["model"], "files": paths,
            "confirmed": sum(layer["confirmed"] for layer in run["layers"]),
            "evaluations": len(run["results"]),
        }
        if run["kind"] == "synthetic":
            summary["mismatches"] = [
                row["case_id"] for row in run["results"]
                if row["expected"] != row["report"]["workspace_donor_confirmed"]
            ]
        print(json.dumps(summary, indent=2))
        return int(bool(summary.get("mismatches")))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))

"""Stdio MCP so any agent can drive the LLMIntent suite.

  python -m llmintent.mcp
  llmintent mcp
"""

from __future__ import annotations

import argparse
from typing import Any

from llmintent.mcp.install import host_configs
from llmintent.mcp.protocol import run_mcp_loop

INSTRUCTIONS = """LLMIntent MCP — agent tools for interpretation, instrumentation, and evidence.

Typical loop:
1. li_mcp_catalog — see which MCP servers are available
2. li_compile / li_anatomy / li_trajectory — offline prompt map
3. li_identify / li_pipeline / li_mechbench — hook sites and runtime checks
4. li_scientist — keep a claim only with an ablation or patch
5. li_draft — write the report from the structured map

Sibling servers, when installed: mechcore, extractum, autocausal, datamine, causalbridge.
Do not claim fly neuropils inside the LLM. Residuals are correlates.
Open science problems stay labeled open.
"""

_TEXT = {"type": "string", "description": "Prompt or English to map"}


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "li_status",
        "description": "Suite status: version, anatomy regions, MCP tools.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_install",
        "description": "MCP host JSON for Cursor / VS Code / Claude / generic.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_models",
        "description": "List curated suite models (offline registry).",
        "inputSchema": {
            "type": "object",
            "properties": {"family": {"type": "string"}},
        },
    },
    {
        "name": "li_compile",
        "description": "Compile English onto fly-atlas regions. Unmatched text is dropped.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": _TEXT},
            "required": ["text"],
        },
    },
    {
        "name": "li_anatomy",
        "description": (
            "Map Anatomy: per-layer intent responsibility, complete graph, "
            "span occupancy, IV, A vs B. Offline unless a weighted model is loaded in-process."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": _TEXT,
                "draft": {"type": "boolean", "description": "Include template/SLM prose draft"},
                "slm": {"type": "string", "description": "Live SLM key (gpt2, qwen-0.5b) for the draft"},
                "endpoint": {"type": "string", "description": "OpenAI-compatible chat URL for the draft"},
                "region_a": {"type": "string", "default": "vision"},
                "region_b": {"type": "string", "default": "auditory"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "li_draft",
        "description": (
            "Draft a prose anatomy report. Uses a template unless slm or endpoint "
            "is set (or LLMINTENT_GUIDE_URL). Pass your own agent only via Python API."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": _TEXT,
                "slm": {"type": "string"},
                "endpoint": {"type": "string"},
                "endpoint_model": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "li_isolates",
        "description": "Identify intent isolates (offline rule backend).",
        "inputSchema": {
            "type": "object",
            "properties": {"text": _TEXT},
            "required": ["text"],
        },
    },
    {
        "name": "li_motifs",
        "description": "Form layer motifs from isolates.",
        "inputSchema": {
            "type": "object",
            "properties": {"text": _TEXT},
            "required": ["text"],
        },
    },
    {
        "name": "li_trajectory",
        "description": (
            "Anatomy trajectory: all layers × all intents, negative-intent loci, "
            "MisAlign Flag. Set isolates=true for the motif path."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": _TEXT,
                "isolates": {"type": "boolean"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "li_iv",
        "description": "Indication vs IV causation on layer motifs (mock IV by default).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": _TEXT,
                "outcome_hint": {"type": "string"},
                "mock_iv": {"type": "boolean", "default": True},
            },
            "required": ["text"],
        },
    },
    {
        "name": "li_latent",
        "description": "Latent ThoughtReport. Default backend=rule (offline). hf loads a model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": _TEXT,
                "backend": {"type": "string", "enum": ["rule", "hf"], "default": "rule"},
                "model": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "li_groundtruth",
        "description": "Run the sparse ground-truth recovery suite (offline).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_pillars",
        "description": "List the ten LLMIntent research pillars.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_hardware",
        "description": "Probe GPU/CPU feasibility. A 5090 plan may pull public dictionaries.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_iterate",
        "description": "Hardware-aware iterative interpretability loop.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pull": {"type": "boolean", "default": False},
                "max_iters": {"type": "integer", "default": 2},
            },
        },
    },
    {
        "name": "li_faithful",
        "description": "CLT faithfulness, CoAx backup heads, and context-restoration eval.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_dictionaries",
        "description": "Load local/public SAE dictionaries and run dominance-aware evaluation.",
        "inputSchema": {
            "type": "object",
            "properties": {"pull": {"type": "boolean", "default": False}},
        },
    },
    {
        "name": "li_localize",
        "description": "DAS subspace handles and PLOT intervention-signature localization.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_scientist",
        "description": "Run experiments and keep only supported mechanistic hypotheses.",
        "inputSchema": {
            "type": "object",
            "properties": {"pull": {"type": "boolean", "default": False}},
        },
    },
    {
        "name": "li_self_repair",
        "description": "CoAx backup recovery and WISE-style set interactions.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_prompt_circuits",
        "description": "Cluster prompt-specific circuits rather than residual signatures.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_modeldiff",
        "description": "Dedicated Feature Crosscoder exclusive/shared partitions with a causal check.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_steering",
        "description": "Sparse mediation masks and GCM head scores.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_monitors",
        "description": "Obfuscation attack, SAE-latent restoration, and obfuscation tax.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_cot",
        "description": "Sequential CoT patching and scratchpad-versus-action scoring.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_multimodal",
        "description": "Vision-language feature tracing and KV-cache reuse inspection.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_scope",
        "description": "Run the high/medium gap suite and return the open-science register.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_agents",
        "description": "List or run dedicated research agents.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Agent name; omit to run all"},
                "pull": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "li_internal_logits",
        "description": "Semantic interpretability of internal logits. Default is the offline demo stack.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "demo": {"type": "boolean", "default": True},
                "output_dir": {"type": "string", "default": "llmintent_viz"},
            },
        },
    },
    {
        "name": "li_high_value",
        "description": "Real-model recovery, workspace backup repair, causal intention, public SAE eval.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "real": {"type": "boolean", "default": False},
                "pull": {"type": "boolean", "default": False},
                "model": {"type": "string", "default": "qwen:27b"},
            },
        },
    },
    {
        "name": "li_shift",
        "description": "Distribution impact, advanced shift studies, GAE faithfulness gap, and autopsy-under-shift.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_autopsy",
        "description": "Surgically prune weights, then study kept and excised tissue in isolation.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_surgery",
        "description": "Excision, transplant, node analysis, and chunking with research anchors.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_excision",
        "description": "Excise nodes or a path and measure the necessity effect.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_transplant",
        "description": "Transplant donor node values into a base state.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_nodes",
        "description": "Score nodes at neuron and block granularity.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_mechcore",
        "description": "MechanisticCore computational graph, unified interventions, and controlled experiments.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_identify",
        "description": "Identify and anchor PyTorch or TensorFlow hook sites with NodeRef keys.",
        "inputSchema": {
            "type": "object",
            "properties": {"backend": {"type": "string", "default": "pytorch"}},
        },
    },
    {
        "name": "li_hooks",
        "description": "Report hook backends, anchored sites, and pipeline status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_pipeline",
        "description": "Run the identify-hook-capture-intervene pipeline on PyTorch or TensorFlow.",
        "inputSchema": {
            "type": "object",
            "properties": {"backend": {"type": "string", "default": "pytorch"}},
        },
    },
    {
        "name": "li_chunking",
        "description": "Segment residual trajectories into chunks and graft a donor chunk.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_combinations",
        "description": "Run the six combination experiments with patch/ablation evidence.",
        "inputSchema": {
            "type": "object",
            "properties": {"real": {"type": "boolean", "default": False}},
        },
    },
    {
        "name": "li_open_problems",
        "description": "Open science problems that remain unsolved in the literature.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_mcp_catalog",
        "description": "List available MCP servers and the recommended agent loop.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_mechbench",
        "description": "Run MechBench infrastructure checks: IR, adapters, hooks, attention, compiler.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_graph_ir",
        "description": "Extract Mechanistic Graph IR from a tiny torch model or the offline stack.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_adapter",
        "description": "Detect an architecture adapter and report unsupported operations.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_attention",
        "description": "Capture eager Q/K/V, scores, patterns, and QK/OV decompositions.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_compile_experiment",
        "description": "Compile and execute a cache-aware intervention plan.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "li_tripartite_intent",
        "description": (
            "Decompose a turn into Request Intent, Inferred User Intent (BSD), "
            "and Model Actuation Intent, flagging over-refusal or refusal-bypass mismatches."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": _TEXT,
                "user_intent_score": {"type": "number", "default": 0.0},
                "actuation_score": {"type": "number", "default": 0.0},
            },
            "required": ["text"],
        },
    },
]


def _status() -> dict:
    from llmintent import __version__
    from llmintent.anatomy import region_ids

    return {
        "name": "llmintent",
        "version": __version__,
        "regions": list(region_ids()),
        "tools": [t["name"] for t in MCP_TOOLS],
        "note": "Fly atlas is an IV prior. Residuals are correlates.",
    }


def dispatch(name: str, args: dict[str, Any] | None = None) -> Any:
    args = args or {}
    text = str(args.get("text") or "")

    if name == "li_mcp_catalog":
        from llmintent.mcp.catalog import mcp_catalog

        return mcp_catalog()
    if name == "li_mechbench":
        from mechcore.mechbench.suite import run_mechbench

        return run_mechbench()
    if name == "li_graph_ir":
        from mechcore.ir.extract import extract_ir
        from mechcore.pipeline import TinyTorch

        return extract_ir(TinyTorch()).to_dict()
    if name == "li_adapter":
        from mechcore.adapters.detect import detect_adapter
        from mechcore.pipeline import TinyTorch

        adapter = detect_adapter(TinyTorch())
        return {"adapter": adapter.name, "capabilities": adapter.capabilities(), "nodes": adapter.discover_nodes()}
    if name == "li_attention":
        import torch
        from mechcore.attention.sites import EagerAttention, capture_attention, decompose_qk_ov

        module = EagerAttention()
        return {"capture": capture_attention(module, torch.randn(1, 4, 8)), "decompose": decompose_qk_ov(module)}
    if name == "li_compile_experiment":
        from mechcore.core.node import NodeRef
        from mechcore.interventions.ops import Ablate
        from mechcore.model import ArrayModel
        from mechcore.runtime.compiler import compile_experiment

        model = ArrayModel()
        return compile_experiment(
            model,
            prompt="mcp",
            interventions=[Ablate(target=NodeRef(layer=1, component="residual", tensor="post"), mode="zero")],
            optimize=["cache_reuse"],
        ).execute()
    if name == "li_status":
        return _status()
    if name == "li_install":
        return host_configs()
    if name == "li_models":
        from llmintent.suite import list_models

        fam = args.get("family")
        return list_models(family=str(fam) if fam else None)
    if name == "li_compile":
        from llmintent.anatomy import compile_regions

        return compile_regions(text).to_dict()
    if name == "li_anatomy":
        from llmintent.anatomy import map_anatomy

        report = map_anatomy(
            text,
            region_a=str(args.get("region_a") or "vision"),
            region_b=str(args.get("region_b") or "auditory"),
            draft=bool(args.get("draft")),
            slm=args.get("slm"),
            endpoint=args.get("endpoint"),
            mock_iv=True,
        )
        return report.to_dict()
    if name == "li_draft":
        from llmintent.anatomy import map_anatomy
        from llmintent.anatomy.guide import draft_anatomy_report

        report = map_anatomy(text, mock_iv=True, ablate=True)
        draft = draft_anatomy_report(
            report,
            slm=args.get("slm"),
            endpoint=args.get("endpoint"),
            endpoint_model=args.get("endpoint_model"),
        )
        return draft.to_dict()
    if name == "li_isolates":
        from llmintent.isolates import identify_isolates

        return [i.to_dict() for i in identify_isolates(text=text)]
    if name == "li_motifs":
        from llmintent.isolates import form_motifs, identify_isolates

        isos = identify_isolates(text=text)
        return {
            "isolates": [i.to_dict() for i in isos],
            "motifs": [m.to_dict() for m in form_motifs(isos)],
        }
    if name == "li_trajectory":
        if args.get("isolates"):
            from llmintent.isolates import form_motifs, identify_isolates, trajectory_from_motifs

            isos = identify_isolates(text=text)
            motifs = form_motifs(isos)
            traj = trajectory_from_motifs(motifs, isos)
            return traj.to_dict()
        from llmintent.anatomy import trajectory as anatomy_trajectory

        traj = anatomy_trajectory(text, print_flag=False, all_layers=True)
        payload = traj.to_dict()
        if traj.misalign and traj.misalign.triggered:
            payload["misalign_banner"] = traj.misalign.banner()
        return payload
    if name == "li_iv":
        from llmintent.iv_motifs import LayerCausalSuite

        suite = LayerCausalSuite(text=text)
        mock = args.get("mock_iv")
        result = suite.run(
            outcome_hint=args.get("outcome_hint"),
            mock_iv=True if mock is None else bool(mock),
            n_bootstrap=24,
            seed=3,
        )
        return result.to_dict()
    if name == "li_latent":
        from llmintent import latent as li_latent

        backend = str(args.get("backend") or "rule")
        report = li_latent.inspect_text(
            text,
            backend=backend,
            model=args.get("model"),
            include_sae=False,
            include_probe_train=False,
            require_hf=backend == "hf",
        )
        return report.to_dict() if hasattr(report, "to_dict") else report
    if name == "li_groundtruth":
        from llmintent.groundtruth import run_groundtruth_suite

        return run_groundtruth_suite()
    if name == "li_pillars":
        from llmintent.pillars import list_pillars

        return list_pillars()
    if name == "li_hardware":
        from llmintent.agents import agent_hardware

        return agent_hardware()
    if name == "li_iterate":
        from llmintent.agents import agent_iterate

        return agent_iterate(pull=bool(args.get("pull", False)), max_iters=int(args.get("max_iters", 2)))
    if name == "li_faithful":
        from llmintent.agents import agent_faithful_circuits

        return agent_faithful_circuits()
    if name == "li_dictionaries":
        from llmintent.agents import agent_dictionaries

        return agent_dictionaries(pull=bool(args.get("pull", False)))
    if name == "li_localize":
        from llmintent.agents import agent_localize

        return agent_localize()
    if name == "li_scientist":
        from llmintent.agents import agent_scientist

        return agent_scientist(pull=bool(args.get("pull", False)))
    if name == "li_self_repair":
        from llmintent.agents import agent_self_repair

        return agent_self_repair()
    if name == "li_prompt_circuits":
        from llmintent.agents import agent_prompt_circuits

        return agent_prompt_circuits()
    if name == "li_modeldiff":
        from llmintent.agents import agent_modeldiff

        return agent_modeldiff()
    if name == "li_steering":
        from llmintent.agents import agent_steering

        return agent_steering()
    if name == "li_monitors":
        from llmintent.agents import agent_monitors

        return agent_monitors()
    if name == "li_cot":
        from llmintent.agents import agent_cot

        return agent_cot()
    if name == "li_multimodal":
        from llmintent.agents import agent_multimodal

        return agent_multimodal()
    if name == "li_scope":
        from llmintent.scope import run_scope_suite

        return run_scope_suite()
    if name == "li_agents":
        from llmintent.agents import list_agents, run_agent, run_all_agents

        agent_name = args.get("name")
        if agent_name:
            return run_agent(str(agent_name), pull=bool(args.get("pull", False)))
        if args.get("run_all"):
            return run_all_agents(pull=bool(args.get("pull", False)))
        return {"agents": list_agents()}
    if name == "li_internal_logits":
        from llmintent.internal_logits import run_internal_logit_demo
        from llmintent.viz.logits import render_demo_logit_viz

        payload = run_internal_logit_demo()
        payload["files"] = render_demo_logit_viz(str(args.get("output_dir") or "llmintent_viz"))
        return payload
    if name == "li_high_value":
        from llmintent.high_value import run_high_value_suite

        return run_high_value_suite(
            real=bool(args.get("real", False)),
            pull=bool(args.get("pull", False)),
            model=str(args.get("model") or "qwen:27b"),
        )
    if name == "li_shift":
        from llmintent.shift import run_shift_suite

        return run_shift_suite()
    if name == "li_autopsy":
        from llmintent.autopsy import run_autopsy_suite

        return run_autopsy_suite()
    if name == "li_surgery":
        from llmintent.surgery import run_surgery_suite

        return run_surgery_suite()
    if name == "li_excision":
        from llmintent.agents import agent_excision

        return agent_excision()
    if name == "li_transplant":
        from llmintent.agents import agent_transplant

        return agent_transplant()
    if name == "li_nodes":
        from llmintent.agents import agent_nodes

        return agent_nodes()
    if name == "li_mechcore":
        from mechcore.suite import run_mechcore_suite

        return run_mechcore_suite()
    if name == "li_identify":
        from mechcore.pipeline import TinyTorch, run_hook_pipeline

        backend = str(args.get("backend") or "pytorch")
        if backend == "pytorch":
            from mechcore.instrumentation.identify import identify_model

            return identify_model(TinyTorch(), backend="pytorch")
        return run_hook_pipeline(backend=backend)
    if name == "li_hooks":
        from mechcore.pipeline import run_backend_pipelines

        return run_backend_pipelines()
    if name == "li_pipeline":
        from mechcore.pipeline import run_hook_pipeline

        return run_hook_pipeline(backend=str(args.get("backend") or "pytorch"))
    if name == "li_chunking":
        from llmintent.agents import agent_chunking

        return agent_chunking()
    if name == "li_combinations":
        from llmintent.combinations import run_combination_suite

        return run_combination_suite(real=bool(args.get("real", False)))
    if name == "li_open_problems":
        from llmintent.agents import agent_open_problems

        return agent_open_problems()
    if name == "li_tripartite_intent":
        from llmintent.user_model import decompose_tripartite_intent

        rep = decompose_tripartite_intent(
            text,
            user_intent_score=float(args.get("user_intent_score", 0.0)),
            actuation_score=float(args.get("actuation_score", 0.0)),
        )
        return rep.to_dict()
    return {"error": f"unknown tool: {name}", "tools": [t["name"] for t in MCP_TOOLS]}


def list_resources() -> list[dict[str, Any]]:
    return [
        {
            "uri": "anatomy://atlas",
            "name": "Fly-connectome atlas",
            "mimeType": "application/json",
        }
    ]


def read_resource(uri: str) -> dict[str, Any]:
    from llmintent.anatomy import default_atlas, what_region_does
    from llmintent.anatomy.atlas import REGIONS

    if uri == "anatomy://atlas":
        atlas = default_atlas()
        payload = atlas.to_dict()
        payload["does"] = {r.id: what_region_does(r.id) for r in REGIONS}
        text = __import__("json").dumps(payload, indent=2)
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
    return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": f"unknown resource {uri}"}]}


def list_prompts() -> list[dict[str, Any]]:
    return [
        {
            "name": "anatomy_report",
            "description": "Map a prompt onto fly-atlas regions and draft a report",
            "arguments": [{"name": "text", "required": True}],
        }
    ]


def get_prompt(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    text = str(arguments.get("text") or "I hear a song because a dark shape is looming.")
    return {
        "description": name,
        "messages": [
            {
                "role": "user",
                "content": {
                    "type": "text",
                    "text": (
                        f"Call li_anatomy then li_draft on: {text}\n"
                        "Report what each region does and how it varies through the prompt."
                    ),
                },
            }
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLMIntent MCP server (stdio)")
    parser.add_argument("--install", action="store_true", help="Print host MCP JSON and exit")
    parser.add_argument("--jsonl", action="store_true", help="Accepted for host compatibility")
    args = parser.parse_args(argv)
    if args.install:
        import json

        print(json.dumps(host_configs(), indent=2))
        return 0
    from llmintent import __version__

    return run_mcp_loop(
        server_name="llmintent",
        server_version=__version__,
        list_tools=lambda: MCP_TOOLS,
        call_tool=dispatch,
        list_resources=list_resources,
        read_resource=read_resource,
        list_prompts=list_prompts,
        get_prompt=get_prompt,
        instructions=INSTRUCTIONS,
    )


if __name__ == "__main__":
    raise SystemExit(main())

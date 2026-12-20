"""Build the optional native library or run a one-shot tool over UTF-8 JSON."""
from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys

from . import build, doctor


def main(argv=None):
    parser = argparse.ArgumentParser(prog="llmintent-native")
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("doctor")
    compile_cmd = commands.add_parser("build")
    compile_cmd.add_argument("--out", required=True)
    tool = commands.add_parser("call")
    tool.add_argument("name")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "build":
            print(build(args.out))
            return 0
        if args.cmd == "doctor":
            print(json.dumps(doctor(), indent=2))
            return 0
        with contextlib.redirect_stdout(sys.stderr):
            from llmintent.mcp.server import MCP_TOOLS, dispatch
            payload = json.load(sys.stdin)
            if not isinstance(payload, dict):
                raise ValueError("tool arguments must be a JSON object")
            schema = next((t["inputSchema"] for t in MCP_TOOLS if t["name"] == args.name), None)
            if schema is None:
                raise ValueError(f"unknown tool {args.name}")
            for field in schema.get("required", []):
                if field not in payload:
                    raise ValueError(f"missing required argument {field}")
            result = dispatch(args.name, payload)
            if isinstance(result, dict) and (result.get("error") or result.get("isError")):
                raise RuntimeError(result.get("error", "tool failed"))
        print(json.dumps(result, default=str, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

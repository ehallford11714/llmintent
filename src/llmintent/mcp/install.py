"""MCP host install snippets for LLMIntent."""

from __future__ import annotations

import sys


def python_exe() -> str:
    return sys.executable or "python"


def server_block() -> dict:
    return {
        "command": python_exe(),
        "args": ["-m", "llmintent.mcp"],
        "env": {
            "PYTHONUTF8": "1",
            "PYTHONPATH": "${workspaceFolder}/src",
        },
    }


def _block(module: str) -> dict:
    return {
        "command": python_exe(),
        "args": ["-m", module],
        "env": {"PYTHONUTF8": "1"},
    }


def host_configs() -> dict:
    from llmintent.mcp.catalog import mcp_catalog

    catalog = mcp_catalog()
    servers = {"llmintent": server_block()}
    for row in catalog["servers"]:
        if row["id"] == "llmintent":
            continue
        servers[row["id"]] = _block(row["module"])
    return {
        "module": "python -m llmintent.mcp",
        "script": "llmintent-mcp",
        "catalog": catalog,
        "hosts": {
            "cursor": {
                "path": ".cursor/mcp.json",
                "config": {"mcpServers": servers},
            },
            "vscode": {
                "path": ".vscode/mcp.json",
                "config": {"servers": {name: {"type": "stdio", **block} for name, block in servers.items()}},
            },
            "claude_code": {
                "path": ".mcp.json",
                "config": {"mcpServers": servers},
            },
            "generic": {
                "path": "mcp.json",
                "config": {"mcpServers": servers},
            },
        },
    }

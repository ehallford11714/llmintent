"""Check the installed SDK and wheel together, without importing from src/."""
import json
import os
from pathlib import Path
from subprocess import run
import sys
import tempfile

from llmintent.native import LIBRARY, SOURCE
from llmintent.mcp.server import MCP_TOOLS, dispatch


def check(prefix: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    sdk_lib = prefix / ("bin" if os.name == "nt" else "lib") / LIBRARY
    os.environ["LLMINTENT_NATIVE_LIB"] = str(sdk_lib.resolve(strict=True))
    if root / "src" in SOURCE.parents:
        raise RuntimeError("install a wheel first and remove src from PYTHONPATH")
    with tempfile.TemporaryDirectory(prefix="llmintent consumer ") as tmp:
        engine = prefix / "bin" / ("llmintent-engine.exe" if os.name == "nt" else "llmintent-engine")
        messages = [
            {"jsonrpc": "2.0", "method": "initialize", "id": 1, "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "method": "tools/list", "id": 2},
            {"jsonrpc": "2.0", "method": "tools/call", "id": 3,
             "params": {"name": "li_compile", "arguments": {"text": "I hear a song"}}},
        ]
        response = run([engine, "mcp"], input="".join(json.dumps(m) + "\n" for m in messages),
                       cwd=tmp, text=True, capture_output=True, check=True, encoding="utf-8")
        init, catalog, result = [json.loads(line)["result"] for line in response.stdout.splitlines()]
        assert init["serverInfo"]["name"] == "llmintent-native"
        names = {tool["name"] for tool in catalog["tools"]}
        assert names == {tool["name"] for tool in MCP_TOOLS} | {"li_run", "li_readout"}
        assert "auditory" in json.loads(result["content"][0]["text"])["regions"]

        cases = [("li_pillars", {}), ("li_models", {}), ("li_agents", {})]
        for text in ("I hear a song then see light", "I want music and I cannot wait",
                     "A dark shape is looming. Then I hear a buzz.", ""):
            cases.extend((name, {"text": text}) for name in
                         ("li_compile", "li_tripartite_intent", "li_isolates"))
        for name, args in cases:
            output = run([engine, "call", name], input=json.dumps(args), text=True,
                         encoding="utf-8", capture_output=True, check=True, cwd=tmp)
            actual = json.loads(output.stdout)
            expected = json.loads(json.dumps(dispatch(name, args)))
            if name == "li_isolates":
                for row in actual + expected:
                    row.pop("rationale")
            elif name in {"li_compile", "li_tripartite_intent"}:
                key = "notes" if name == "li_compile" else "caveats"
                actual.pop(key)
                expected.pop(key)
            assert actual == expected, (name, args, actual, expected)

        def execute(*args):
            run(args, cwd=tmp, check=True)

        execute("cmake", "-S", root / "tests/native_consumer", "-B", "build",
                f"-DCMAKE_PREFIX_PATH={prefix.as_posix()}",
                f"-DLLMINTENT_EXAMPLE={(SOURCE / 'tests/smoke.cpp').as_posix()}")
        execute("cmake", "--build", "build", "--config", "Release")
        execute("ctest", "--test-dir", "build", "-C", "Release", "--output-on-failure")
        execute("cargo", "run", "--manifest-path", SOURCE / "Cargo.toml",
                "--release", "--locked", "--offline", "--example", "intervene")
        execute(sys.executable, "-m", "pytest", "-o", "pythonpath=", "-q",
                root / "tests/test_native.py")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(strict=True))

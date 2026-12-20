"""Check the installed SDK and wheel together, without importing from src/."""
import os
from pathlib import Path
from subprocess import run
import sys
import tempfile

from llmintent.native import LIBRARY, SOURCE


def check(prefix: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    sdk_lib = prefix / ("bin" if os.name == "nt" else "lib") / LIBRARY
    os.environ["LLMINTENT_NATIVE_LIB"] = str(sdk_lib.resolve(strict=True))
    if root / "src" in SOURCE.parents:
        raise RuntimeError("install a wheel first and remove src from PYTHONPATH")
    with tempfile.TemporaryDirectory(prefix="llmintent consumer ") as tmp:
        def execute(*args):
            run(args, cwd=tmp, check=True)

        execute("cmake", "-S", root / "tests/native_consumer", "-B", "build",
                f"-DCMAKE_PREFIX_PATH={prefix.as_posix()}",
                f"-DLLMINTENT_PYTHON={Path(sys.executable).as_posix()}",
                f"-DLLMINTENT_EXAMPLE={(SOURCE / 'tests/smoke.cpp').as_posix()}")
        execute("cmake", "--build", "build", "--config", "Release")
        execute("ctest", "--test-dir", "build", "-C", "Release", "--output-on-failure")
        execute("cargo", "run", "--manifest-path", SOURCE / "Cargo.toml",
                "--locked", "--offline", "--target-dir", "rust-build",
                "--example", "intervene", "--", sys.executable)
        execute(sys.executable, "-m", "pytest", "-o", "pythonpath=", "-q",
                root / "tests/test_native.py")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(strict=True))

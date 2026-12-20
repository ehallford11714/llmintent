"""Explicit, optional CPU kernels shared with Rust and C++17.

No compilation, dynamic loading or subprocesses occur at import time.
"""
from __future__ import annotations

import ctypes as ct
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent
LIBRARY = (
    "llmintent_native.dll" if os.name == "nt" else
    "libllmintent_native.dylib" if sys.platform == "darwin" else
    "libllmintent_native.so"
)
_D = ct.c_double
_N = ct.c_size_t
_PTR = ct.POINTER(_D)


class _Span(ct.Structure):
    _fields_ = [("data", _PTR), ("len", _N)]


class _Summary(ct.Structure):
    _fields_ = [("top_index", _N), ("probability", _D), ("entropy", _D)]


@dataclass(frozen=True)
class LogitSummary:
    top_index: int
    probability: float
    entropy: float


def _row(values):
    a = np.asarray(values)
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iuf":
        raise ValueError("expected a nonempty real vector")
    return np.require(a, dtype=np.float64, requirements=["C", "A"])


def _span(a):
    return _Span(a.ctypes.data_as(_PTR), a.size)


def _check(status):
    if status == 4:
        raise IndexError("feature index out of bounds")
    if status in (1, 2, 3):
        raise ValueError({1: "incompatible dimensions", 2: "non-finite value",
                          3: "expected normalized probabilities"}[status])
    if status:
        raise RuntimeError(f"native backend returned status {status}")


def build(output: str | Path) -> Path:
    """Compile the bundled crate offline, with all build files under output."""
    cargo = shutil.which("cargo")
    if not cargo:
        raise RuntimeError("Install Rust with Cargo and a native linker to build the optional library")
    target = Path(output).expanduser().resolve()
    subprocess.run(
        [cargo, "build", "--manifest-path", str(SOURCE / "Cargo.toml"), "--lib",
         "--release", "--offline", "--locked", "--target-dir", str(target)],
        cwd=SOURCE, check=True,
    )
    return (target / "release" / LIBRARY).resolve(strict=True)


def doctor() -> dict:
    """Report the local runtime without loading any user-specified binary."""
    system = platform.system()
    distro = {}
    if system == "Linux":
        try:
            distro = platform.freedesktop_os_release()
        except OSError:
            pass
    configured = os.environ.get("LLMINTENT_NATIVE_LIB")
    return {
        "os": system, "release": platform.release(), "machine": platform.machine(),
        "distribution": distro.get("PRETTY_NAME"),
        "wsl": system == "Linux" and ("microsoft" in platform.release().lower()
                                     or "WSL_DISTRO_NAME" in os.environ),
        "python": platform.python_version(), "interpreter": sys.executable,
        "library_name": LIBRARY, "source": str(SOURCE),
        "configured_library": configured,
        "library_exists": bool(configured and Path(configured).expanduser().is_file()),
        "tools_on_path": {t: shutil.which(t) for t in ("rustc", "cargo", "cmake", "cl", "g++", "clang++")},
    }


class NativeEngine:
    """Load an explicitly selected trusted library. Inputs stay unchanged."""

    def __init__(self, library: str | Path | None = None):
        path = library or os.environ.get("LLMINTENT_NATIVE_LIB")
        if not path:
            raise ValueError("Pass a library path or set LLMINTENT_NATIVE_LIB")
        self.path = Path(path).expanduser().resolve(strict=True)
        lib = self._lib = ct.CDLL(str(self.path))
        lib.li_abi_version.argtypes = []
        lib.li_abi_version.restype = ct.c_uint32
        if lib.li_abi_version() != 1:
            raise RuntimeError("expected LLMIntent native ABI 1")
        for name, args in {
            "sso_score": [_D, _D, _PTR],
            "entropy": [_Span, _PTR],
            "kl_divergence": [_Span, _Span, _PTR],
            "cosine_intensity": [_Span, _Span, _PTR],
            "summarize_logits": [_Span, ct.POINTER(_Summary)],
            "readout": [_Span, _Span, _PTR, _N],
            "steer": [_Span, _Span, _D, _PTR, _N],
            "project_out": [_Span, _Span, _PTR, _N],
            "patch": [_Span, ct.POINTER(_Span), ct.POINTER(_N), _N, _PTR, _N],
        }.items():
            fn = getattr(lib, "li_" + name)
            fn.argtypes, fn.restype = args, ct.c_int32

    @staticmethod
    def _scalar(fn, *args):
        out = _D()
        _check(fn(*args, ct.byref(out)))
        return out.value

    @staticmethod
    def _vector(size, fn, *args):
        out = np.empty(size, dtype=np.float64)
        _check(fn(*args, out.ctypes.data_as(_PTR), size))
        return out

    def sso_score(self, semantic, structural):
        return self._scalar(self._lib.li_sso_score, semantic, structural)

    def entropy(self, p):
        a = _row(p)
        return self._scalar(self._lib.li_entropy, _span(a))

    def kl_divergence(self, p, q):
        a, b = _row(p), _row(q)
        return self._scalar(self._lib.li_kl_divergence, _span(a), _span(b))

    def cosine_intensity(self, x, pole):
        a, b = _row(x), _row(pole)
        return self._scalar(self._lib.li_cosine_intensity, _span(a), _span(b))

    def summarize_logits(self, logits) -> LogitSummary:
        a, out = _row(logits), _Summary()
        _check(self._lib.li_summarize_logits(_span(a), ct.byref(out)))
        return LogitSummary(out.top_index, out.probability, out.entropy)

    def readout(self, state, weights):
        a, w = _row(state), np.asarray(weights)
        if w.ndim != 2 or w.shape[1] != a.size:
            raise ValueError("weights must have shape (vocabulary, hidden)")
        flat = _row(w.ravel())
        return self._vector(w.shape[0], self._lib.li_readout, _span(a), _span(flat))

    def steer(self, state, direction, coefficient=1.0):
        a, d = _row(state), _row(direction)
        return self._vector(a.size, self._lib.li_steer, _span(a), _span(d), coefficient)

    def project_out(self, state, direction):
        a, d = _row(state), _row(direction)
        return self._vector(a.size, self._lib.li_project_out, _span(a), _span(d))

    def patch(self, state, donor, indices):
        a, ids = _row(state), np.asarray(indices)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError("expected integer feature indices")
        if np.any(ids < 0) or np.any(ids >= a.size):
            raise IndexError("feature index out of bounds")
        ids = np.require(ids, dtype=np.uintp, requirements=["C", "A"])
        source = None
        if donor is not None:
            data = _row(donor)
            source = ct.byref(_span(data))
        return self._vector(a.size, self._lib.li_patch, _span(a), source,
                            ids.ctypes.data_as(ct.POINTER(_N)), ids.size)

    def ablate(self, state, indices):
        return self.patch(state, None, indices)

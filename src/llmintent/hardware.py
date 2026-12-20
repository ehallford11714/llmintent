"""Hardware feasibility for iterative interpretability loops.

The loop always starts on local testbeds. If a CUDA GPU such as an RTX 5090
is present and free memory / disk allow it, later iterations may pull public
SAE/CLT dictionaries or run larger activation batches.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class HardwareProfile:
    device: str
    gpu_name: str | None
    cuda: bool
    vram_total_gb: float
    vram_free_gb: float
    ram_gb: float
    disk_free_gb: float
    tier: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "gpu_name": self.gpu_name,
            "cuda": self.cuda,
            "vram_total_gb": round(self.vram_total_gb, 2),
            "vram_free_gb": round(self.vram_free_gb, 2),
            "ram_gb": round(self.ram_gb, 2),
            "disk_free_gb": round(self.disk_free_gb, 2),
            "tier": self.tier,
            "notes": list(self.notes),
        }


@dataclass
class FeasibilityPlan:
    tier: str
    device: str
    allow_pull: bool
    allow_public_sae: bool
    allow_public_clt: bool
    allow_small_model: bool
    max_batch: int
    max_features: int
    dictionary_budget_gb: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "device": self.device,
            "allow_pull": self.allow_pull,
            "allow_public_sae": self.allow_public_sae,
            "allow_public_clt": self.allow_public_clt,
            "allow_small_model": self.allow_small_model,
            "max_batch": self.max_batch,
            "max_features": self.max_features,
            "dictionary_budget_gb": self.dictionary_budget_gb,
            "reasons": list(self.reasons),
        }


def _ram_gb() -> float:
    try:
        import psutil  # type: ignore

        return float(psutil.virtual_memory().total) / 1e9
    except Exception:
        if os.name == "nt":
            try:
                import ctypes

                class _Mem(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = _Mem()
                stat.dwLength = ctypes.sizeof(_Mem)
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
                return float(stat.ullTotalPhys) / 1e9
            except Exception:
                return 0.0
        try:
            pages = os.sysconf("SC_PAGE_SIZE")
            count = os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            return 0.0
        return float(pages * count) / 1e9 if pages > 0 and count > 0 else 0.0


def probe_hardware(cache_dir: str | Path | None = None) -> HardwareProfile:
    """Detect CUDA, Metal, RAM, and free disk."""
    notes: list[str] = []
    cuda = False
    gpu_name = None
    vram_total = 0.0
    vram_free = 0.0
    device = "cpu"
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        if cuda:
            device = "cuda"
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            vram_total = float(props.total_memory) / 1e9
            free, total = torch.cuda.mem_get_info(0)
            vram_free = float(free) / 1e9
            vram_total = float(total) / 1e9
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
            gpu_name = "Apple Metal"
            notes.append("Metal uses shared system memory. CUDA VRAM figures do not apply.")
    except Exception as exc:
        notes.append(f"torch accelerator probe failed: {exc}")

    ram = _ram_gb()
    root = Path(cache_dir).expanduser().absolute() if cache_dir else Path.home()
    try:
        # The model cache may not exist on first use.
        while not root.exists() and root.parent != root:
            root = root.parent
        disk_free = float(shutil.disk_usage(root).free) / 1e9
    except Exception:
        disk_free = 0.0

    name = (gpu_name or "").lower()
    if cuda and ("5090" in name or vram_total >= 20):
        tier = "cuda_5090" if "5090" in name else "cuda_high"
    elif cuda and vram_total >= 8:
        tier = "cuda_mid"
    elif cuda:
        tier = "cuda_low"
    elif device == "mps":
        tier = "mps"
    else:
        tier = "cpu"
    if cuda and vram_free < 4:
        notes.append("GPU free memory is below 4 GB; large pulls stay disabled.")
    return HardwareProfile(
        device=device,
        gpu_name=gpu_name,
        cuda=cuda,
        vram_total_gb=vram_total,
        vram_free_gb=vram_free,
        ram_gb=ram,
        disk_free_gb=disk_free,
        tier=tier,
        notes=notes,
    )


def feasibility_plan(
    profile: HardwareProfile | None = None,
    *,
    pull: bool = True,
) -> FeasibilityPlan:
    """Choose what the iterative loop may pull or run on this machine."""
    hw = profile or probe_hardware()
    reasons = [f"tier={hw.tier}", f"device={hw.device}"]
    allow_pull = bool(pull and hw.disk_free_gb >= 8)
    if pull and not allow_pull:
        reasons.append("disk free < 8 GB; public pulls disabled")
    if hw.tier in ("cpu", "mps"):
        return FeasibilityPlan(
            tier=hw.tier,
            device=hw.device,
            allow_pull=False,
            allow_public_sae=False,
            allow_public_clt=False,
            allow_small_model=False,
            max_batch=16,
            max_features=32,
            dictionary_budget_gb=0.0,
            reasons=reasons + [f"{hw.device.upper()}: local testbeds only"],
        )
    if hw.tier == "cuda_low" or hw.vram_free_gb < 4:
        return FeasibilityPlan(
            tier=hw.tier,
            device=hw.device,
            allow_pull=False,
            allow_public_sae=False,
            allow_public_clt=False,
            allow_small_model=False,
            max_batch=32,
            max_features=64,
            dictionary_budget_gb=0.0,
            reasons=reasons + ["low free VRAM: stay on local dictionaries"],
        )
    if hw.tier == "cuda_mid":
        return FeasibilityPlan(
            tier=hw.tier,
            device=hw.device,
            allow_pull=allow_pull,
            allow_public_sae=allow_pull,
            allow_public_clt=False,
            allow_small_model=hw.vram_free_gb >= 6,
            max_batch=64,
            max_features=256,
            dictionary_budget_gb=2.0,
            reasons=reasons + ["mid GPU: public SAE allowed, CLT pull held"],
        )
    # 5090 / high VRAM
    return FeasibilityPlan(
        tier=hw.tier,
        device=hw.device,
        allow_pull=allow_pull,
        allow_public_sae=allow_pull,
        allow_public_clt=allow_pull and hw.vram_free_gb >= 10,
        allow_small_model=hw.vram_free_gb >= 8,
        max_batch=128,
        max_features=1024,
        dictionary_budget_gb=6.0 if hw.vram_free_gb >= 12 else 3.0,
        reasons=reasons + ["high-VRAM GPU: public SAE/CLT pulls allowed when disk permits"],
    )

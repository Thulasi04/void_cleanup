"""Probe PyTorch before loading weights. Keep this service single-process."""

import gc
import os
import platform
import subprocess
from functools import lru_cache

GIB = 1024**3
MIN_TOTAL = float(os.getenv("FGT_MIN_TOTAL_GIB", "20"))
MIN_FREE = float(os.getenv("FGT_MIN_FREE_GIB", "16"))
RESERVE = float(os.getenv("FGT_RESERVE_GIB", "4"))
if not all(0 < x < 1024 for x in (MIN_TOTAL, MIN_FREE, RESERVE)):
    raise ValueError("Invalid FGT memory settings")

blocked = ""
worker_memory = None


@lru_cache
def apple_name():
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "Apple Silicon"


@lru_cache
def probe():
    import torch

    # A CUDA build may load but lack kernels for the installed GPU.
    x = torch.ones((16, 16), device="cuda")
    if (x @ x)[0, 0].item() != 16:
        raise RuntimeError("CUDA kernel check failed")
    torch.cuda.synchronize()
    return True


def inspect():
    info = dict(
        name="No CUDA device detected",
        manufacturer="Unknown",
        cuda=False,
        compatible=False,
        total=None,
        free=None,
        used=None,
        allocated=None,
        reserved=None,
        reason="CUDA unavailable",
        cuda_build=None,
    )
    try:
        import torch

        info["cuda_build"] = torch.version.cuda
        info["cuda"] = torch.cuda.is_available() and bool(torch.version.cuda)
        if info["cuda"]:
            name = torch.cuda.get_device_name()
            info.update(name=name, manufacturer="NVIDIA")
            free, total = torch.cuda.mem_get_info()
            info.update(
                total=total / GIB,
                free=free / GIB,
                used=(total - free) / GIB,
                allocated=torch.cuda.memory_allocated() / GIB,
                reserved=torch.cuda.memory_reserved() / GIB,
            )
            if free < 128 * 1024**2:
                info["reason"] = "Insufficient free memory for CUDA probe"
            else:
                info.update(compatible=probe(), reason="")
        elif platform.system() == "Darwin" and platform.machine() == "arm64":
            info.update(
                name=apple_name(),
                manufacturer="Apple",
                reason="Unified memory · no CUDA",
            )
        elif torch.version.hip and torch.cuda.is_available():
            info.update(name=torch.cuda.get_device_name(), manufacturer="AMD")
        else:
            try:
                name = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    timeout=2,
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).splitlines()[0]
                info.update(
                    name=name,
                    manufacturer="NVIDIA",
                    reason="NVIDIA detected but PyTorch CUDA unavailable",
                )
            except (OSError, subprocess.SubprocessError, IndexError):
                pass
    except Exception as exc:
        info["reason"] = f"CUDA check failed · {exc}"
    info["worker"] = worker_memory
    return info


def rejection(hw):
    if blocked:
        return blocked
    if not hw["cuda"] or not hw["compatible"] or hw["manufacturer"] != "NVIDIA":
        return hw["reason"] or "Compatible NVIDIA CUDA required"
    if hw["total"] < MIN_TOTAL:
        return f"Total VRAM below {MIN_TOTAL:g} GiB threshold"
    if hw["free"] < MIN_FREE or hw["free"] <= RESERVE:
        return f"Insufficient free VRAM · minimum {MIN_FREE:g} GiB, reserve {RESERVE:g} GiB"
    return ""


def release():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except RuntimeError:
        pass

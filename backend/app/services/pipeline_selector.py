"""Serial selection with a single automatic fallback. Never publish partial windows."""

from pathlib import Path
from tempfile import TemporaryDirectory
import logging
from . import gpu_manager as gpu, sam2_service as sam, export_service
from .e2_service import E2HQ
from .fgt_service import FGT, CPUFGT
from .vace_service import VACE, LocalVACE
from .lama_pipeline import LaMa


def status():
    hw = gpu.inspect()
    reason = FGT.check_compatibility(hw) if not hw["worker"] else ""
    return dict(
        **hw,
        vace_local_warning=LocalVACE.check_compatibility(hw),
        e2hq_warning=E2HQ.check_compatibility(hw),
        fgt_cpu_warning=CPUFGT.check_compatibility(hw),
        vace_warning=VACE.check_compatibility(hw),
        sam=sam.CHECKPOINT.is_file(),
        lama=not LaMa.check_compatibility(hw),
        candidate="lama" if reason else "fgt",
        warning=reason,
        thresholds=dict(total=gpu.MIN_TOTAL, free=gpu.MIN_FREE, reserve=gpu.RESERVE),
    )


def render(d, m, r, progress, job):
    if not r.objects:
        raise ValueError("Confirm at least one object")
    progress("GPU compatibility check · releasing SAM 2.1")
    sam.unload_model()
    hw = gpu.inspect()
    primary = {
        "auto": FGT,
        "e2hq": E2HQ,
        "fgt": FGT,
        "vace": VACE,
        "vace_local": LocalVACE,
        "fgt_cpu": CPUFGT,
        "lama": LaMa,
    }[r.pipeline]
    fallback = None
    if primary is not LaMa:
        fallback = primary.check_compatibility(hw) or None
        if primary in (FGT, CPUFGT) and m["frames"] < 5:
            fallback = "FGT needs at least five frames"
    candidates = [LaMa] if fallback or primary is LaMa else [primary, LaMa]
    for backend in candidates:
        if backend is LaMa:
            if fallback:
                progress(f"Switching to LaMa · {fallback}")
            reason = LaMa.check_compatibility(hw)
            if reason:
                raise RuntimeError(f"{fallback or ''} {reason}".strip())
        adapter = backend(progress)
        with TemporaryDirectory(dir=d) as temp:
            folder = Path(temp)
            try:
                adapter.load_model()
                adapter.process_video(d, m, r, folder)
            except Exception as exc:
                if backend is LaMa:
                    raise
                if backend is LocalVACE:
                    if (
                        isinstance(exc, MemoryError)
                        or "out of memory" in str(exc).lower()
                    ):
                        LocalVACE.blocked = True
                        fallback = "Local VACE memory failure. Disabled until restart."
                    else:
                        fallback = (
                            str(exc)
                            if isinstance(exc, VACE.Error)
                            else "Local VACE load or inference failed · "
                            + type(exc).__name__
                        )
                    continue
                if backend is VACE:
                    fallback = (
                        str(exc)
                        if isinstance(exc, VACE.Error)
                        else "Invalid VACE response or processing failure"
                    )
                    continue
                logging.exception(
                    "%s failed, discarding partial frames", backend.__name__
                )
                fallback = str(exc) or type(exc).__name__
                if backend is FGT and (
                    isinstance(exc, MemoryError) or "out of memory" in fallback.lower()
                ):
                    gpu.blocked = (
                        "FGT disabled after memory failure until server restart"
                    )
                    fallback = gpu.blocked + " · " + fallback
                continue
            finally:
                adapter.unload_model()
            progress("Video reconstruction complete")
            result = export_service.export(d, m, job, folder, progress)
            name, key = {
                E2HQ: ("E2FGVI-HQ · CPU · Non-commercial", "e2hq"),
                FGT: ("FGT Video Inpainting", "fgt"),
                LocalVACE: ("Wan VACE 1.3B · Local", "vace_local"),
                CPUFGT: ("FGT Video Inpainting · CPU", "fgt_cpu"),
                VACE: ("Wan VACE 14B · Hugging Face", "vace"),
                LaMa: ("SAM 2.1 + LaMa", "lama"),
            }[backend]
            return dict(
                **result,
                method=name,
                pipeline=key,
                temporal=backend is not LaMa or r.temporal,
                fallback=fallback,
            )

"""Serial selection with a single automatic fallback. Never publish partial windows."""

from pathlib import Path
from tempfile import TemporaryDirectory
from . import gpu_manager as gpu, sam2_service as sam, export_service
from .diffueraser_service import DiffuEraser, HOST as DIFFUERASER_HOST
from .vace_service import VACE
from .wan_service import LocalVACE, status as wan_status, validate_video
from . import void_service, quadmask_service
from .lama_pipeline import LaMa


def status():
    hw = gpu.inspect()
    return dict(
        **hw,
        diffueraser_warning=DiffuEraser.check_compatibility(hw),
        diffueraser_remote=bool(DIFFUERASER_HOST),
        wan=wan_status(),
        vace_local_warning=LocalVACE.check_compatibility(hw),
        vace_warning=VACE.check_compatibility(hw),
        sam=sam.CHECKPOINT.is_file(),
        lama=not LaMa.check_compatibility(hw),
        candidate="lama",
    )


def render(d, m, r, progress, job):
    if not r.objects:
        raise ValueError("Confirm at least one object")
    progress("GPU compatibility check · releasing SAM 2.1")
    sam.unload_model()
    hw = gpu.inspect()
    if r.pipeline == "void":
        from uuid import uuid4
        if not hw["compatible"] or hw["total"] < 39:
            raise ValueError("Netflix VOID requires a CUDA GPU with at least 40 GB VRAM.")
        if not void_service.hardware()["weights"]:
            raise ValueError("Install VOID Pass 1 and CogVideoX-Fun weights.")
        prepared = uuid4().hex
        request = r.model_copy(update=dict(prepared=prepared, auto=False, background=r.prompt))
        quadmask_service.prepare(d, m, request, progress, prepared)
        result = void_service.infer(d, m, request, progress, job)
        return dict(**result, method="Netflix VOID · Pass 1", pipeline="void", fallback=None)
    primary = {
        "propainter": DiffuEraser,
        "auto": LaMa,
        "diffueraser": DiffuEraser,
        "vace": VACE,
        "vace_local": LocalVACE,
        "lama": LaMa,
    }[r.pipeline]
    fallback = None
    if primary is not LaMa:
        fallback = primary.check_compatibility(hw) or None
    candidates = [LaMa] if fallback or primary is LaMa else [primary, LaMa]
    if primary in (DiffuEraser, LocalVACE):
        if fallback:
            raise ValueError(fallback)
        candidates = [primary]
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
                if backend is not VACE:
                    raise
                if backend is VACE:
                    fallback = (
                        str(exc)
                        if isinstance(exc, VACE.Error)
                        else "Invalid VACE response or processing failure"
                    )
                    continue
            finally:
                adapter.unload_model()
            progress("Video reconstruction complete")
            if backend in (DiffuEraser, LocalVACE) and r.test_only:
                from .video_processor import ff
                progress("Saving test preview")
                work = d / job
                work.mkdir()
                ff("-framerate", m["rate"], "-i", folder / "%08d.jpg",
                   "-c:v", "libx264", "-pix_fmt", "yuv444p" if (m["width"] | m["height"]) % 2 else "yuv420p",
                   "-movflags", "+faststart", work / "test.mp4")
                validate_video(work / "test.mp4",m["width"],m["height"],m["rate"],adapter.metrics["frames"])
                return dict(test=True, pipeline=r.pipeline, metrics=adapter.metrics,
                            url=f"/api/video/sample/{d.name}/{job}")
            if backend is LocalVACE:
                result = export_service.export(d, m, job, folder, progress, validate=validate_video)
            else:
                result = export_service.export(d, m, job, folder, progress)
            if backend in (DiffuEraser, LocalVACE):
                result["metrics"] = adapter.metrics
            name, key = {
                DiffuEraser: ("DiffuEraser · ProPainter + diffusion", "diffueraser"),
                LocalVACE: ("Wan VACE 1.3B · Local", "vace_local"),
                VACE: ("Wan VACE 14B · Hugging Face", "vace"),
                LaMa: ("SAM 2.1 + LaMa", "lama"),
            }[backend]
            if r.pipeline == "propainter":
                name, key = "ProPainter", "propainter"
            return dict(
                **result,
                method=name,
                pipeline=key,
                temporal=backend is not LaMa or r.temporal,
                fallback=fallback,
            )

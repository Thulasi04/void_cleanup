"""GPU environment only. Calls the two upstream stages in run_diffueraser.py order."""
import gc
import json
from pathlib import Path
from diffueraser_worker import align_prior, validate_prior
import sys
import time

sys.path.insert(0, str(Path.cwd()))
import torch

folder = Path(sys.argv[1])
spec = json.loads((folder / "request.json").read_text())
metrics = {}
start = time.monotonic()


def stage(message):
    (folder / "stage").write_text(message)


def run():
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("GPU testing requires the NVIDIA office machine.")
    from diffueraser.diffueraser import DiffuEraser
    from propainter.inference import Propainter, get_device

    device = get_device()
    if device.type != "cuda":
        raise RuntimeError("ProPainter requires CUDA and cuDNN. Check the GPU environment.")
    free, total = torch.cuda.mem_get_info()
    metrics.update(gpu=torch.cuda.get_device_name(), total=total / 2**30, free=free / 2**30)
    torch.cuda.reset_peak_memory_stats()
    if free < 2**30:
        raise RuntimeError("Less than 1 GiB free. Close other GPU jobs before inference.")
    video, mask, prior, output = [str(folder / name) for name in
        ("video.mp4", "mask.mp4", "priori.mp4", "diffueraser_result.mp4")]
    length = spec["seconds"]
    stage("Loading ProPainter")
    prop = Propainter("weights/propainter", device=device)
    stage("ProPainter · reconstructing the masked background")
    prop.forward(video, mask, prior, video_length=length, ref_stride=10,
                 neighbor_length=10, subvideo_length=50, mask_dilation=8)
    del prop
    gc.collect()
    torch.cuda.empty_cache()
    aligned = str(folder / "aligned.mp4")
    stage("Checking ProPainter reconstruction")
    align_prior(prior, aligned, spec["rate"])
    validate_prior(aligned, spec["frames"], spec["rate"])
    if spec.get("prior_only"):
        import subprocess
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", aligned,
                        "-vf", f"scale={spec['size'][0]}:{spec['size'][1]}", "-c:v", "libx264", "-crf", "0", output], check=True)
        return
    stage("Loading DiffuEraser")
    model = DiffuEraser(device, "weights/stable-diffusion-v1-5", "weights/sd-vae-ft-mse",
                        "weights/diffuEraser", ckpt="2-Step")
    stage("DiffuEraser · refining the ProPainter reconstruction")
    model.forward(video, mask, aligned, output, max_img_size=spec["limit"],
                  video_length=length, mask_dilation_iter=8, guidance_scale=None, blended=True)
    torch.cuda.synchronize()


try:
    run()
except torch.cuda.OutOfMemoryError:
    metrics["error"] = "CUDA out of memory. Close GPU applications or select a smaller resolution."
    raise
except ImportError as exc:
    metrics["error"] = f"DiffuEraser dependency error: {exc}"
    raise
except Exception as exc:
    metrics["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    raise
finally:
    if "gpu" in metrics:
        metrics["peak"] = torch.cuda.max_memory_allocated() / 2**30
    metrics["seconds"] = time.monotonic() - start
    if metrics.get("error") and "peak" in metrics:
        metrics["error"] += f" · Peak allocated {metrics['peak']:.2f} GiB · {metrics['seconds']:.1f} s"
    print("DiffuEraser", metrics, file=sys.stderr)
    (folder / "metrics.json").write_text(json.dumps(metrics))

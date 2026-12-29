"""Isolated native Wan2.1 VACE inference. One model instance per complete job."""
import json
from pathlib import Path
import sys
import time
from wan_files import SOURCE, DIRECTORY, verify

folder = Path(sys.argv[1])
sys.path.insert(0, str(SOURCE))
metrics = {}


def report(message):
    print(message, flush=True)
    (folder / "stage").write_text(message)


def run():
    if sys.argv[2] == "download":
        verify(True, report)
        return
    import torch
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("VACE requires the NVIDIA office GPU.")
    import cv2
    import decord
    import flash_attn
    import wan
    from wan.configs import WAN_CONFIGS

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unavailable. Check the CUDA build and GPU.")
    torch.ones(1, device="cuda").sum().item()
    free, total = torch.cuda.mem_get_info()
    metrics.update(gpu=torch.cuda.get_device_name(), total=total/2**30, free=free/2**30)
    if free < 2**30:
        raise RuntimeError("Less than 1 GiB free. Close other GPU jobs.")
    torch.cuda.reset_peak_memory_stats()
    verify(False, report)
    cfg = json.loads((folder / "request.json").read_text())
    width, height = cfg["size"]
    if not cfg["windows"]:
        raise ValueError("No VACE inputs")
    report("Loading Wan2.1-VACE-1.3B")
    started = time.monotonic()
    model = wan.WanVace(config=WAN_CONFIGS["vace-1.3B"], checkpoint_dir=str(DIRECTORY),
                        device_id=0, rank=0, t5_cpu=True)
    torch.cuda.synchronize()
    metrics.update(load=time.monotonic()-started, inference=0)
    original = model.vid_proc.load_video_pair

    def aligned(*args):
        pair = original(*args)
        if list(pair[2]) != list(range(length)):
            raise RuntimeError("Wan selected misaligned frame indices. Check input timestamps.")
        return pair

    model.vid_proc.load_video_pair = aligned
    for k, (start, count, length) in enumerate(cfg["windows"]):
        work = folder / str(k)
        report(f"Preparing VACE conditioning · {k+1}/{len(cfg['windows'])}")
        video, mask, refs = model.prepare_source([str(work/"src_video.mp4")],
            [str(work/"src_mask.mp4")], [None], length, (width, height), torch.device("cuda"))
        if video[0].shape != (3,length,height,width) or mask[0].shape != (1,length,height,width):
            raise ValueError("Unexpected Wan video or mask shape")
        report(f"Running VACE inference · {k+1}/{len(cfg['windows'])}")
        started = time.monotonic()
        result = model.generate(cfg["prompt"], video, mask, refs, size=(width,height),
            frame_num=length, shift=16, sample_solver="unipc", sampling_steps=50,
            guide_scale=5.0, offload_model=True)
        torch.cuda.synchronize()
        metrics["inference"] += time.monotonic()-started
        if tuple(result.shape) != (3,length,height,width) or not torch.isfinite(result).all():
            raise RuntimeError("VACE returned incomplete or invalid frames")
        for i in range(count):
            image = ((result[:,i].float().clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).cpu().numpy()
            if not cv2.imwrite(str(folder / f"prediction-{start+i}.png"), image[:,:,::-1]):
                raise OSError("Could not write VACE prediction")
        del video, mask, refs, result
    metrics["peak"] = torch.cuda.max_memory_allocated()/2**30


try:
    run()
except Exception as exc:
    text = str(exc)
    if "out of memory" in text.lower() or isinstance(exc, MemoryError):
        text = "VACE ran out of memory. Close other GPU jobs and try a shorter clip."
    elif sys.argv[2] == "download" and not isinstance(exc, ValueError):
        text = "VACE download failed. Check network, disk space and Hugging Face access."
    metrics["error"] = f"{type(exc).__name__}: {text[:350]}"
    if "gpu" in metrics:
        import torch
        metrics["error"] += f" · Peak allocated {torch.cuda.max_memory_allocated()/2**30:.1f} GiB"
    raise
finally:
    (folder / "metrics.json").write_text(json.dumps(metrics))

"""Official Wan 1.3B masked video-to-video adapter."""
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import time
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from ... import wan_files as files
from .pipeline_base import Pipeline, read_frame
from . import mask_manager, export_service
from .video_processor import ff

PROMPT = ("Remove the masked object and reconstruct the missing background naturally. "
          "Preserve the original camera movement, scene structure, lighting, textures, "
          "surrounding objects and temporal consistency. Do not introduce new objects or change unmasked areas.")
SIZES = ((832, 480), (480, 832))


def installed():
    return files.PYTHON.is_file() and (files.SOURCE / "wan/vace.py").is_file()


def status():
    return dict(model=files.MODEL, directory=str(files.DIRECTORY), installed=installed(),
                missing=files.missing(), prompt=PROMPT)


def worker(folder, progress, action):
    if not installed():
        raise ValueError("Run ./setup-vace.sh on the NVIDIA machine first.")
    args = [files.PYTHON, files.ROOT / "backend/wan_worker.py", folder, action]
    env = dict(os.environ, VACE_MODEL_DIR=str(files.DIRECTORY))
    deadline = time.monotonic() + 14400
    stage = folder / "stage"
    with subprocess.Popen(args, cwd=files.SOURCE, env=env, start_new_session=True) as proc:
        try:
            while proc.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("VACE timed out after four hours.")
                progress(stage.read_text() if stage.exists() else "Starting VACE worker")
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                proc.kill()
    path = folder / "metrics.json"
    if not path.exists():
        raise RuntimeError("VACE worker stopped. Check dependencies, memory and server logs.")
    metrics = json.loads(path.read_text())
    if proc.returncode or metrics.get("error"):
        raise RuntimeError(metrics.get("error") or "VACE failed. Check server logs.")
    return metrics


def download(d, m, r, progress, job):
    with TemporaryDirectory() as tmp:
        worker(Path(tmp), progress, "download")
    return status()


def validate_video(path, width, height, rate, count):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,time_base:frame=best_effort_timestamp",
        "-of", "json", path], timeout=120)
    info = json.loads(raw)
    if not info.get("streams"):
        raise ValueError("No readable video stream")
    stream = info["streams"][0]
    frames = info.get("frames", [])
    if (stream["width"], stream["height"], len(frames)) != (width, height, count):
        raise ValueError("Video/mask dimensions or frame count do not match.")
    tick, fps = Fraction(stream["time_base"]), Fraction(rate)
    if Fraction(stream["avg_frame_rate"]) != fps or any(
        "best_effort_timestamp" not in f or
        abs(int(f["best_effort_timestamp"]) * tick - i / fps) > tick / 2
        for i, f in enumerate(frames)):
        raise ValueError("Video/mask FPS or timestamps do not match. Supply constant-rate clips.")


def prepare(d, m, r, folder, progress):
    size = (r.width, r.height)
    if size not in SIZES:
        raise ValueError("VACE 1.3B supports 832 × 480 or 480 × 832.")
    if not r.prompt.strip():
        raise ValueError("Enter a VACE prompt.")
    width, height = size
    factor = min(width / m["width"], height / m["height"])
    sw, sh = (max(1, round(m[key]*factor)) for key in ("width", "height"))
    x, y = (width-sw)//2, (height-sh)//2
    count = min(17, m["frames"]) if r.test_only else m["frames"]
    first = 0
    if r.test_only:
        anchor = next((i for i in sorted(range(m["frames"]), key=lambda i: abs(i-r.frame))
                       if mask_manager.combined(d, r.objects, i, m).any()), None)
        if anchor is None:
            raise ValueError("The selected VACE mask is empty.")
        first = max(0, min(anchor-count//2, m["frames"]-count))
    windows = []
    for offset in range(0, count, 81):
        n = min(81, count-offset)
        length = max(5, ((n-1+3)//4)*4+1)
        if not any(mask_manager.combined(d, r.objects, first+offset+i, m).any() for i in range(n)):
            continue
        work = folder / str(len(windows))
        work.mkdir()
        found = False
        for i in range(length):
            if i < n:
                progress(f"Preparing VACE frame {offset+i+1}/{count}")
                image, mask = read_frame(d, m, r.objects, first+offset+i)
                video = np.zeros((height,width,3), np.uint8)
                video[y:y+sh,x:x+sw] = cv2.resize(image, (sw,sh), interpolation=cv2.INTER_AREA)
                matte = np.zeros((height,width), np.uint8)
                matte[y:y+sh,x:x+sw] = cv2.resize(mask, (sw,sh), interpolation=cv2.INTER_NEAREST)*255
                # VACE MV2V conditioning uses neutral grey for missing content.
                video[matte > 0] = 127
                if mask.any() and not matte.any():
                    raise ValueError("Mask too small after resizing. Enlarge the selection.")
                found |= bool(matte.any())
            for name, frame in (("src_video",video), ("src_mask",matte)):
                if not cv2.imwrite(str(work/f"{name}-{i}.png"), frame):
                    raise OSError("Unable to write VACE inputs")
        if not found:
            raise ValueError("Empty VACE window")
        for name in ("src_video", "src_mask"):
            path = work / (name+".mp4")
            ff("-framerate", m["rate"], "-i", work/f"{name}-%d.png", "-an",
               "-c:v","libx264","-crf",0,"-bf",0,"-pix_fmt","yuv420p",path)
            validate_video(path,width,height,m["rate"],length)
        windows.append((offset,n,length))
    if not windows:
        raise ValueError("No visible mask in this clip")
    spec = dict(windows=windows,size=size,prompt=r.prompt.strip())
    (folder/"request.json").write_text(json.dumps(spec))
    return first,count,(x,y,sw,sh)


class LocalVACE(Pipeline):
    @staticmethod
    def check_compatibility(hw):
        if hw.get("cuda") and not hw.get("compatible"):
            return "VACE CUDA check failed. " + hw.get("reason","Check PyTorch and NVIDIA drivers.")
        if not hw.get("compatible") or hw.get("manufacturer") != "NVIDIA":
            return "VACE inference requires the NVIDIA office GPU with CUDA."
        if not installed():
            return "Install the native Wan worker with ./setup-vace.sh."
        if files.missing():
            return "Missing model files. Download VACE weights."
        return ""

    def load_model(self):
        self.progress("Checking VACE video and masks")

    def unload_model(self):
        pass

    def process_video(self,d,m,r,folder):
        first,count,(x,y,w,h) = prepare(d,m,r,folder,self.progress)
        self.metrics = worker(folder,self.progress,"infer")
        self.metrics.update(frames=count,width=r.width,height=r.height,start=first,
                            output_width=m["width"],output_height=m["height"])
        for i in range(count):
            self.progress(f"Reconstructing VACE frame {i+1}/{count}")
            image, mask = read_frame(d,m,r.objects,first+i)
            if mask.any():
                path = folder/f"prediction-{i}.png"
                result = cv2.imread(str(path)) if path.is_file() else None
                if result is None or result.shape[:2] != (r.height,r.width):
                    raise ValueError(f"VACE output missing or invalid at frame {first+i+1}")
                resized = cv2.resize(result[y:y+h,x:x+w], (m["width"],m["height"]), interpolation=cv2.INTER_CUBIC)
                region = mask.astype(bool)
                image[region] = resized[region]
            export_service.write(folder,i,image)

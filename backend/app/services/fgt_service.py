"""Adapter to hitachinsk/FGT tool/video_inpainting.py at b6b01e3."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import cv2
import numpy as np
from . import gpu_manager as gpu, export_service
from .video_processor import ROOT
from .pipeline_base import Pipeline, read_frame

REPO = ROOT / "models/fgt"
WORKER = Path(__file__).with_name("fgt_worker.py")
WINDOW = int(os.getenv("FGT_WINDOW", "12"))
CONTEXT = int(os.getenv("FGT_CONTEXT", "2"))
FILES = (
    "tool/video_inpainting.py",
    "tool/configs/object_removal.yaml",
    "LAFC/flowCheckPoint/raft-things.pth",
    "FGT/checkpoint/fgt.pth.tar",
    "LAFC/checkpoint/lafc.pth.tar",
    "FGT/checkpoint/FGT_config.yaml",
    "LAFC/checkpoint/LAFC_config.yaml",
)
DEPS = (
    "cvbase",
    "scipy",
    "skimage",
    "yaml",
    "torchvision",
    "imageio",
    "imageio_ffmpeg",
    "matplotlib",
)


def windows(n):
    # Keep each output frame exactly once, with extra context at both ends.
    # LAFC uses three flows at interval three, requiring at least five frames.
    if not 6 <= WINDOW <= 48 or not 0 <= CONTEXT < WINDOW // 2:
        raise ValueError("Invalid FGT_WINDOW or FGT_CONTEXT")
    size = min(WINDOW, n)
    if size < 5:
        raise ValueError("FGT needs at least five frames")
    first = 0
    while first < n:
        start = min(max(0, first - CONTEXT), n - size)
        end = start + size
        last = end if end == n else end - CONTEXT
        yield start, end, first, last
        first = last


def geometry(m):
    scale = min(432 / m["width"], 256 / m["height"])
    w, h = [max(1, round(m[k] * scale)) for k in ("width", "height")]
    x, y = (432 - w) // 2, (256 - h) // 2
    return np.s_[y : y + h, x : x + w], (w, h)


class FGT(Pipeline):
    cpu = False

    @staticmethod
    def check_compatibility(hw):
        reason = gpu.rejection(hw)
        if reason:
            return reason
        return FGT.assets()

    @staticmethod
    def assets():
        for name in FILES:
            path = REPO / name
            if not path.is_file() or path.stat().st_size == 0:
                return f"Missing FGT asset · {name}"
        missing = [p for p in DEPS if importlib.util.find_spec(p) is None]
        return "Missing FGT dependencies · " + ", ".join(missing) if missing else ""

    def load_model(self):
        # The CLI owns model construction. Defer it until the first real window.
        self.process = None
        self.ready = False
        self.progress("FGT preflight · preparing first inference window")

    def unload_model(self):
        process = getattr(self, "process", None)
        if process and process.poll() is None:
            process.kill()
            process.wait()
        self.process = None
        gpu.worker_memory = None
        gpu.release()

    def execute(self, tmp):
        hw = gpu.inspect()
        reason = self.check_compatibility(hw)
        if reason:
            raise RuntimeError(reason)
        stats = tmp / "memory.json"
        args = [
            sys.executable,
            "-u",
            str(WORKER),
            str(stats),
            str(gpu.RESERVE),
            "--opt",
            "configs/object_removal.yaml",
            "--path",
            str(tmp / "rgb"),
            "--path_mask",
            str(tmp / "mask"),
            "--outroot",
            str(tmp / "out"),
            "--vis_frame",
        ]
        env = {**os.environ, "MPLCONFIGDIR": str(tmp), "OMP_NUM_THREADS": "2"}
        if self.cpu:
            args = [sys.executable, "-u", "video_inpainting.py", *args[5:]]
            env["CUDA_VISIBLE_DEVICES"] = ""
        self.progress(
            "Loading RAFT, LAFC and FGT · "
            + ("temporal inference" if self.ready else "compatibility preflight")
        )
        log = tmp / "inference.log"
        with log.open("wb") as f:
            self.process = subprocess.Popen(
                args,
                cwd=REPO / "tool",
                stdout=f,
                stderr=subprocess.STDOUT,
                env=env,
            )
            start = time.monotonic()
            while self.process.poll() is None:
                if time.monotonic() - start > float(
                    os.getenv("FGT_TIMEOUT_SECONDS", "900")
                ):
                    raise TimeoutError("FGT window timed out")
                if stats.exists():
                    gpu.worker_memory = {
                        k: round(v / gpu.GIB, 3)
                        for k, v in json.loads(stats.read_text()).items()
                    }
                try:
                    self.process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
        if self.process.returncode:
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 8192))
                details = f.read().decode(errors="replace").strip()
            if self.process.returncode in (86, -9, 137) or any(
                k in details.lower()
                for k in (
                    "out of memory",
                    "memoryerror",
                    "insufficient free",
                    "alloc_failed",
                    "cannot allocate memory",
                )
            ):
                raise MemoryError("FGT worker exceeded memory budget or was killed")
            raise RuntimeError(
                "FGT worker failed · "
                + (details.splitlines() or ["no output"])[-1][:300]
            )
        gpu.worker_memory = None

    def process_video(self, d, m, r, folder):
        region, size = geometry(m)
        for start, end, first, last in windows(m["frames"]):
            with tempfile.TemporaryDirectory(dir=folder) as t:
                tmp = Path(t).resolve()
                (tmp / "rgb").mkdir()
                (tmp / "mask").mkdir()
                active = False
                for i in range(start, end):
                    img, mask = read_frame(d, m, r.objects, i)
                    canvas = np.zeros((256, 432, 3), np.uint8)
                    hole = np.zeros((256, 432), np.uint8)
                    canvas[region] = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                    hole[region] = (
                        cv2.resize(
                            mask.astype(np.float32), size, interpolation=cv2.INTER_AREA
                        )
                        > 0
                    ) * 255
                    active |= bool(mask.any())
                    for name, array in (("rgb", canvas), ("mask", hole)):
                        if not cv2.imwrite(
                            str(tmp / name / f"{i - start:05}.png"), array
                        ):
                            raise OSError("Cannot stage FGT input")
                if active:
                    self.execute(tmp)
                for i in range(first, last):
                    img, mask = read_frame(d, m, r.objects, i)
                    if active:
                        out = cv2.imread(str(tmp / f"out/frames/{i - start:05}.png"))
                        if out is None or out.shape != (256, 432, 3):
                            raise ValueError("Missing or invalid FGT output")
                        restored = cv2.resize(
                            out[region],
                            (m["width"], m["height"]),
                            interpolation=cv2.INTER_LANCZOS4,
                        )
                        alpha = cv2.GaussianBlur(
                            cv2.dilate(mask, np.ones((5, 5), np.uint8)).astype(
                                np.float32
                            ),
                            (5, 5),
                            1,
                        )
                        img = cv2.blendLinear(restored, img, alpha, 1 - alpha)
                    export_service.write(folder, i, img)
                if active and not self.ready:
                    self.progress("FGT preflight passed · first window reconstructed")
                self.ready |= active
                self.progress(f"FGT temporal inpainting · {last}/{m['frames']} frames")
        if not self.ready:
            raise ValueError("Empty removal mask")


class CPUFGT(FGT):
    cpu = True

    @staticmethod
    def check_compatibility(hw):
        return FGT.assets()

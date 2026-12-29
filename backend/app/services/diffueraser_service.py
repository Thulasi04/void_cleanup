"""Prepare aligned binary masks and run the upstream DiffuEraser CLI."""
import os
import json
import math
from fractions import Fraction
import re
import subprocess
import zipfile

import cv2
import numpy as np

from ... import diffueraser_worker as worker
from . import export_service, mask_manager
from .pipeline_base import Pipeline, read_frame
from .video_processor import ff

HOST = os.getenv("DIFFUERASER_SSH_HOST", "").strip()


def remote(folder, frames):
    result = folder / "diffueraser_result.mp4"
    with zipfile.ZipFile(folder / "inputs.zip", "w") as archive:
        for name in worker.FILES:
            archive.write(folder / name, name)
    with (folder / "inputs.zip").open("rb") as src, result.open("wb") as dst:
        subprocess.run([
            "ssh", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=15",
            HOST, "python3 ~/void_cleanup/backend/diffueraser_worker.py", str(frames),
        ], stdin=src, stdout=dst, check=True, timeout=7500)
    with zipfile.ZipFile(result) as archive:
        info = json.loads(archive.read("metrics.json"))
        if info.get("error"):
            raise RuntimeError(info["error"])
        (folder / "metrics.json").write_text(json.dumps(info))
        archive.extract("diffueraser_result.mp4", folder / "remote")
    return folder / "remote/diffueraser_result.mp4"


def blend_repair(original, filled, mask):
    # Fully replace selected pixels and feather only the outer three pixels.
    alpha = mask.astype(np.float32)
    edge = cv2.GaussianBlur(alpha, (7, 7), 1.5)
    alpha = np.maximum(alpha, edge)[:, :, None]
    return np.rint(original * (1 - alpha) + filled * alpha).astype(np.uint8)


class DiffuEraser(Pipeline):
    @staticmethod
    def check_compatibility(hw):
        if HOST:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", HOST):
                return "Set DIFFUERASER_SSH_HOST to an SSH config alias."
            return ""
        if hw.get("cuda") and not hw["compatible"]:
            return "CUDA check failed. " + hw.get("reason", "Check the NVIDIA driver.")
        if not hw["compatible"]:
            return "GPU testing requires the NVIDIA office machine."
        return worker.missing()

    def load_model(self):
        self.progress("DiffuEraser · preparing video and masks")

    def unload_model(self):
        pass  # Inference runs in a separate process.

    def process_video(self, d, m, r, folder):
        count = min(24, m["frames"]) if r.test_only else m["frames"]
        w, h = m["width"], m["height"]
        if count < 22:
            raise ValueError("DiffuEraser requires at least 22 frames.")
        start = 0
        if r.test_only:
            # Use a contiguous sample containing a visible selection.
            anchor = next((i for i in sorted(range(m["frames"]), key=lambda i: abs(i-r.frame))
                           if mask_manager.combined(d, r.objects, i, m).any()), None)
            if anchor is None:
                raise ValueError("Select a non-empty object.")
            start = max(0, min(anchor - count // 2, m["frames"] - count))
        width, height = r.width, r.height
        size = ((width + 7) // 8 * 8, (height + 7) // 8 * 8)
        scale = min(width / w, height / h)
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = (size[0] - sw) // 2, (size[1] - sh) // 2
        masks = folder / "masks"
        masks.mkdir()
        found = False
        for i in range(count):
            mask = mask_manager.combined(d, r.objects, start+i, m)
            found |= bool(mask.any())
            mask_manager.save(masks / f"{i:08}.png", mask)
        if not found:
            raise ValueError("Select a non-empty object for DiffuEraser.")
        for src, name, flags, offset in (
            (d / "frames/%08d.jpg", "video.mp4", "lanczos", start),
            (masks / "%08d.png", "mask.mp4", "neighbor", 0),
        ):
            # Scale before chroma subsampling so odd offsets remain pixel-aligned.
            vf = f"format=yuv444p,scale={sw}:{sh}:flags={flags},pad={size[0]}:{size[1]}:{x}:{y},setsar=1"
            ff("-framerate", m["rate"], "-start_number", offset, "-i", src,
               "-frames:v", count, "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv444p",
               "-crf", 0, folder / name)
        spec = dict(frames=count, size=size, prior_only=r.pipeline == "propainter", seconds=math.ceil(count / Fraction(m["rate"])), limit=max(size), rate=m["rate"])
        (folder / "request.json").write_text(json.dumps(spec))
        self.progress("Loading ProPainter" if spec["prior_only"] else "Starting ProPainter → DiffuEraser")
        try:
            result = remote(folder, count) if HOST else worker.infer(folder, count, self.progress)
        except (OSError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
            raise RuntimeError("DiffuEraser failed. Check GPU, weights and server logs.") from exc
        if not result.is_file():
            raise ValueError("DiffuEraser returned incomplete output.")
        self.metrics = json.loads((folder / "metrics.json").read_text())
        self.metrics.update(start=start, frames=count, width=width, height=height, padded=size)
        self.progress("Blending the repair into the original frames")
        cap = cv2.VideoCapture(str(result))
        try:
            for i in range(count):
                ok, image = cap.read()
                if not ok or image.shape[1::-1] != size:
                    raise ValueError("DiffuEraser returned incomplete or misaligned frames.")
                original, mask = read_frame(d, m, r.objects, start+i)
                filled = cv2.resize(image[y:y+sh, x:x+sw], (w, h), interpolation=cv2.INTER_CUBIC)
                if spec["prior_only"]:
                    region = cv2.dilate(mask, np.ones((7, 7), np.uint8)).astype(bool)
                    original[region] = filled[region]
                else:
                    original = blend_repair(original, filled, mask)
                export_service.write(folder, i, original)
            if cap.read()[0]:
                raise ValueError("DiffuEraser returned extra frames.")
        finally:
            cap.release()

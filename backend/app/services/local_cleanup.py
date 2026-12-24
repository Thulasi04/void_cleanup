"""Locked-camera clean plate compositing on CPU. Optional generated clean plate."""
import base64
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from .mask_manager import combined
from functools import partial
from . import gemini_local, gemini_plate, lama_service, plate_compositor
from .video_processor import encode
from .texture import expand
from .motion_fill import Background


def render(d, m, r, progress, job):
    if not r.objects:
        raise ValueError("Choose a tracked object.")
    h, w, n = m["height"], m["width"], m["frames"]
    radius, feather = (8 if r.plate else 5), 1.0
    guidance = None
    google = getattr(r,"gemini_image",False)
    lama = getattr(r, "lama", None)
    if lama is None:
        lama = not google and not r.plate and lama_service.WEIGHTS.is_file()
    if sum([google,lama,bool(r.plate)])>1:
        raise ValueError("Choose one background source.")
    fallback = None

    def generate(image, mask):
        nonlocal fallback, label
        if google:
            try:
                return gemini_plate.generate(image, mask)
            except ValueError as error:
                fallback = str(error)
                label = "LaMa"
                progress(f"{fallback} Switching to LaMa on this Mac.")
        return lama_service.generate(image, mask)

    generator = None
    if google or lama:
        label = "Gemini 3.1 Flash Lite Image" if google else "LaMa"
        generator = partial(plate_compositor.restore,
                            generator=generate,
                            label=label)
    method = "Uploaded clean plate" if r.plate else "Visible frames only"
    if getattr(r, "gemini_guidance", False):
        progress("Gemini · analyzing selected regions")
        advice = gemini_local.analyze(d, m, r)
        radius += {"precise":-2, "normal":0, "fringe":3}[advice.edge]
        feather = {"smooth":1.7, "textured":1.1, "structured":0.75}[advice.surface]
        guidance = dict(**advice.model_dump(), radius=radius, feather=feather)
    size = radius*2+1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size,size))

    def frame(i):
        image = cv2.imread(str(d / f"frames/{i:08}.jpg"))
        if image is None or image.shape[:2] != (h,w):
            raise ValueError(f"Invalid source frame {i+1}")
        mask = combined(d, r.objects, i, m).astype(np.uint8)
        return image, cv2.dilate(mask, kernel)

    stable = None
    if r.plate:
        data = base64.b64decode(r.plate.split(",")[-1], validate=True)
        plate = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if plate is None or plate.shape[:2] != (h,w):
            raise ValueError(f"Use an aligned {w} × {h} background still.")
    else:
        # Accumulate only observations outside all foreground tracks.
        sums = np.zeros((h,w,3), np.float32)
        counts = np.zeros((h,w), np.float32)
        for i in range(n):
            image, mask = frame(i)
            visible = 1 - mask
            cv2.accumulate(image, sums, mask=visible)
            counts += visible
            progress(f"Building background · {i+1}/{n}")
        missing = counts == 0
        sums /= np.maximum(counts,1)[...,None]
        plate = cv2.convertScaleAbs(sums)
        if missing.any():
            # Stabilize a stationary object's outline against SAM edge jitter.
            stable = ((counts < n) & (expand(missing.astype(np.uint8),60)>0)).astype(np.uint8)
            stable = expand(stable,4)
            background = Background(frame,n,plate,stable,progress,
                                    generator)
            method = f"{label} + multiband blending" if generator else "Local texture matching"
            stable = expand(stable,6)
        del sums, counts

    work = d / job
    work.mkdir()
    changed = False
    with TemporaryDirectory(dir=work) as folder:
        for i in range(n):
            image, mask = frame(i)
            if stable is not None:
                mask |= stable
                plate = background.apply(i,image)
            if mask.any():
                changed = True
                alpha = cv2.GaussianBlur(mask.astype(np.float32), (5,5), feather)
                cv2.blendLinear(plate, image, alpha, 1-alpha, dst=image)
            if not cv2.imwrite(str(Path(folder) / f"{i:08}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY,98]):
                raise ValueError("Could not write local composite.")
            progress(f"Compositing · {i+1}/{n}")
        if not changed:
            raise ValueError("The selected tracks are empty.")
        progress("Encoding local MP4 with source audio")
        encode(Path(folder), work/"clean.mp4", m["rate"], d/m["source"])
    (d/"latest").write_text(job)
    return dict(fallback=fallback, guidance=guidance, url=f"/api/video/export/{d.name}?job={job}", frames=n, method=method)

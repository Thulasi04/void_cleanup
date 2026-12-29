"""Opt-in client for the protected Hugging Face container in deploy/vace."""

import base64
import os
import re
import cv2
import httpx
import numpy as np
from .pipeline_base import Pipeline, read_frame
from .export_service import write

W, H = 832, 480


def encode(img, ext):
    ok, data = cv2.imencode(ext, img)
    if not ok:
        raise ValueError("Encoding failed")
    return base64.b64encode(data).decode("ascii")


class VACE(Pipeline):
    label = "VACE 14B · cloud"

    class Error(RuntimeError):
        pass

    @staticmethod
    def check_compatibility(hw):
        if not os.getenv("HF_TOKEN", "").strip():
            return "Set HF_TOKEN in .env and restart."
        if not re.fullmatch(
            r"https://[a-z0-9.-]+\.endpoints\.huggingface\.cloud/?",
            os.getenv("HF_ENDPOINT_URL", ""),
        ):
            return "Set HF_ENDPOINT_URL to your protected VACE endpoint in .env and restart."
        return ""

    def load_model(self):
        self.client = None
        reason = self.check_compatibility({})
        if reason:
            raise self.Error(reason)
        self.client = httpx.Client(
            headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"].strip()},
            timeout=httpx.Timeout(600, connect=15),
            follow_redirects=False,
        )

    def infer(self, frames, masks):
        try:
            res = self.client.post(
                os.environ["HF_ENDPOINT_URL"], json={"frames": frames, "masks": masks}
            )
        except httpx.HTTPError:
            raise self.Error("VACE connection failed or timed out") from None
        if res.status_code != 200:
            raise self.Error(f"VACE endpoint HTTP {res.status_code}")
        outputs = res.json()["frames"]
        if not isinstance(outputs, list) or len(outputs) != len(frames):
            raise self.Error("VACE returned incomplete frames")
        return outputs

    def process_video(self, d, m, r, folder):
        w, h, n = m["width"], m["height"], m["frames"]
        scale = min(W / w, H / h)
        a, b = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = (W - a) // 2, (H - b) // 2

        def pad(img, interp):
            return cv2.copyMakeBorder(
                cv2.resize(img, (a, b), interpolation=interp),
                y,
                H - b - y,
                x,
                W - a - x,
                cv2.BORDER_CONSTANT,
            )

        changed = False
        for start in range(0, n, 13):
            stop = min(start + 13, n)
            first, last = max(0, start - 2), min(n, stop + 2)
            frames, masks = [], []
            active = False
            for i in range(first, last):
                image, mask = read_frame(d, m, r.objects, i)
                if start <= i < stop and mask.any():
                    active = True
                frames.append(encode(pad(image, cv2.INTER_AREA), ".jpg"))
                masks.append(
                    encode(
                        pad(
                            cv2.dilate(mask, np.ones((5, 5), np.uint8)) * 255,
                            cv2.INTER_NEAREST,
                        ),
                        ".png",
                    )
                )
            if active:
                changed = True
                self.progress(f"{self.label} inpainting {start + 1}–{stop}/{n}")
                out = self.infer(frames, masks)
            for i in range(start, stop):
                image, mask = read_frame(d, m, r.objects, i)
                if mask.any():
                    data = base64.b64decode(out[i - first], validate=True)
                    gen = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if gen is None or gen.shape != (H, W, 3):
                        raise self.Error("Invalid VACE frame size")
                    repair = cv2.resize(
                        gen[y : y + b, x : x + a], (w, h), interpolation=cv2.INTER_CUBIC
                    )
                    cv2.copyTo(repair, mask, image)
                write(folder, i, image)
        if not changed:
            raise ValueError("Empty removal mask")

    def unload_model(self):
        if self.client:
            self.client.close()

"""Per-frame LaMa, with optional motion-compensated stabilization."""

import cv2
import numpy as np
from .pipeline_base import Pipeline, read_frame
from . import lama_service, export_service
from .plate_compositor import restore


def stabilize(previous, current, mask, old_mask):
    # Limit optical-flow allocations and reject scene cuts or large changes.
    x, y, w, h = cv2.boundingRect(mask)
    area = np.s_[max(0, y - 24) : y + h + 24, max(0, x - 24) : x + w + 24]
    new, old = current[area], previous[area]
    height, width = new.shape[:2]
    scale = min(1, 512 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    a, b = [
        cv2.cvtColor(cv2.resize(img, size), cv2.COLOR_BGR2GRAY) for img in (new, old)
    ]
    if min(size) < 8 or cv2.absdiff(a, b).mean() > 28:
        return
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    flow = cv2.resize(flow, (width, height)) / scale
    yy, xx = np.indices((height, width), dtype=np.float32)
    flow[:, :, 0] += xx
    flow[:, :, 1] += yy
    warped = cv2.remap(old, flow, None, cv2.INTER_LINEAR)
    valid = cv2.remap(old_mask[area], flow, None, cv2.INTER_NEAREST) & mask[area]
    delta = cv2.absdiff(new, warped).max(axis=2).astype(np.float32)
    weight = (0.35 * valid * np.clip(1 - delta / 32, 0, 1)).astype(np.float32)
    new[:] = cv2.blendLinear(warped, new, weight, 1 - weight)


class LaMa(Pipeline):
    @staticmethod
    def check_compatibility(hw):
        if not lama_service.WEIGHTS.is_file():
            return "LaMa weights missing. Run ./setup.sh"
        return ""

    def load_model(self):
        self.progress("Model loading · LaMa CPU")
        lama_service.session()

    def process_video(self, d, m, r, folder):
        previous = old_mask = None
        changed = False
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        for i in range(m["frames"]):
            img, mask = read_frame(d, m, r.objects, i)
            if mask.any():
                changed = True
                mask = cv2.dilate(mask, kernel)

                def stage(message):
                    self.progress(f"LaMa inpainting {i + 1}/{m['frames']} · {message}")

                img = restore(
                    img, mask, img, stage, generator=lama_service.generate, label="LaMa"
                )
                if r.temporal and previous is not None:
                    self.progress(f"Temporal processing · {i + 1}/{m['frames']}")
                    stabilize(previous, img, mask, old_mask)
            elif i % 10 == 0:
                self.progress(
                    f"Reconstruction · preserving frame {i + 1}/{m['frames']}"
                )
            export_service.write(folder, i, img)
            if r.temporal:
                previous, old_mask = img, mask
        if not changed:
            raise ValueError("Empty removal mask")

    def unload_model(self):
        lama_service.session.cache_clear()

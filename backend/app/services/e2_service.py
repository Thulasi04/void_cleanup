"""Opt-in E2FGVI-HQ research adapter. Keep each model call bounded on Apple Silicon."""

import cv2
import numpy as np
from . import export_service, gpu_manager
from .video_processor import ROOT
from .pipeline_base import Pipeline, read_frame
from .mask_manager import combined

WEIGHTS = ROOT / "models/e2fgvi-hq.pth"


def region(mask):
    x, y, w, h = cv2.boundingRect(mask)
    height, width = mask.shape
    margin = max(48, min(128, max(w, h) // 3))
    return np.s_[
        max(0, y - margin) : min(height, y + h + margin),
        max(0, x - margin) : min(width, x + w + margin),
    ]


class E2HQ(Pipeline):
    @staticmethod
    def check_compatibility(hw):
        if not WEIGHTS.is_file() or not (ROOT / "models/e2_cpu/e2fgvi_hq.py").is_file():
            return "E2FGVI-HQ missing. Run ./setup-e2fgvi.sh."
        return ""

    def load_model(self):
        from .e2_weights import read_weights
        from models.e2_cpu.e2fgvi_hq import InpaintGenerator

        self.progress("Loading E2FGVI-HQ · CPU")
        self.model = InpaintGenerator(init_weights=False)
        self.model.load_state_dict(read_weights(WEIGHTS), strict=True)
        self.model.eval()

    def infer(self, images, masks):
        import torch

        h, w = images[0].shape[:2]
        # Limit attention memory to six frames on a 540 by 540 grid.
        scale = min(1, 540 / w, 540 / h)
        a, b = max(1, round(w * scale)), max(1, round(h * scale))
        inputs = []
        for img, mask in zip(images, masks):
            rgb = (
                cv2.resize(img, (a, b), interpolation=cv2.INTER_AREA)[
                    :, :, ::-1
                ].astype(np.float32)
                / 127.5
                - 1
            )
            hole = (
                cv2.resize(
                    mask.astype(np.float32), (a, b), interpolation=cv2.INTER_AREA
                )
                > 0
            )
            rgb[hole] = 0
            inputs.append(
                cv2.copyMakeBorder(rgb, 0, (-b) % 60, 0, (-a) % 108, cv2.BORDER_REFLECT)
            )
        with torch.inference_mode():
            batch = (
                torch.from_numpy(np.stack(inputs))
                .permute(0, 3, 1, 2)
                .contiguous()
                .unsqueeze(0)
            )
            pred, _ = self.model(batch, len(inputs))
            if not torch.isfinite(pred).all():
                raise RuntimeError("Non-finite E2FGVI-HQ output")
            return (
                ((pred[:, :, :b, :a].permute(0, 2, 3, 1) + 1) * 127.5)
                .clamp(0, 255)
                .byte()
                .numpy()
            )

    def process_video(self, d, m, r, folder):
        count = m["frames"]
        if count < 2:
            raise ValueError("E2FGVI-HQ requires at least two frames")
        union = np.zeros((m["height"], m["width"]), np.uint8)
        for i in range(count):
            union |= combined(d, r.objects, i, m).astype(np.uint8)
        if not union.any():
            raise ValueError("Empty removal mask")
        roi = region(union)
        h, w = union[roi].shape
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        start = 0
        while start < count:
            first = max(0, min(start - 1, count - 6))
            end = min(count, first + 6)
            stop = end if end == count else end - 1
            images, masks = [], []
            for i in range(first, end):
                frame, mask = read_frame(d, m, r.objects, i)
                images.append(frame[roi].copy())
                masks.append(cv2.dilate(mask[roi], kernel))
            self.progress(f"E2FGVI-HQ · CPU · frames {start + 1}–{stop} of {count}")
            if any(mask.any() for mask in masks):
                predictions = self.infer(images, masks)
            for i in range(start, stop):
                frame, _ = read_frame(d, m, r.objects, i)
                k = i - first
                if masks[k].any():
                    patch = cv2.resize(
                        predictions[k][:, :, ::-1],
                        (w, h),
                        interpolation=cv2.INTER_CUBIC,
                    )
                    alpha = cv2.GaussianBlur(masks[k].astype(np.float32), (5, 5), 1)
                    frame[roi] = cv2.blendLinear(patch, frame[roi], alpha, 1 - alpha)
                export_service.write(folder, i, frame)
            self.progress(f"E2FGVI-HQ · {stop}/{count} frames reconstructed")
            start = stop

    def unload_model(self):
        self.model = None
        gpu_manager.release()

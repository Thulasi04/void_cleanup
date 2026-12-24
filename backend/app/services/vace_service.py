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


class LocalVACE(VACE):
    label = "VACE 1.3B · local CUDA"
    blocked = False

    @staticmethod
    def check_compatibility(hw):
        from importlib.util import find_spec

        if LocalVACE.blocked:
            return "VACE disabled after memory failure until restart."
        if not hw.get("compatible") or hw.get("manufacturer") != "NVIDIA":
            return "Local VACE requires NVIDIA CUDA."
        if hw["free"] < 16:
            return "Local VACE needs at least 16 GiB free by policy."
        if any(
            find_spec(k) is None
            for k in (
                "diffusers",
                "accelerate",
                "transformers",
                "sentencepiece",
                "huggingface_hub",
            )
        ):
            return "Install backend/vace-requirements.txt."
        return ""

    def load_model(self):
        import torch
        from diffusers import WanVACEPipeline
        from huggingface_hub import snapshot_download

        if not torch.cuda.is_bf16_supported():
            raise self.Error("VACE requires BF16 support.")
        self.progress(
            "Loading VACE 1.3B from Hugging Face · first download may take several minutes"
        )
        path = snapshot_download(
            "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
            token=os.getenv("HF_TOKEN", "").strip() or False,
            allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"],
        )
        free, total = torch.cuda.mem_get_info()
        if free < 16 * 1024**3:
            raise self.Error("Insufficient free VRAM for VACE.")
        self.previous_limit = torch.cuda.get_per_process_memory_fraction()
        torch.cuda.set_per_process_memory_fraction(
            min(self.previous_limit, (free - 4 * 1024**3) / total)
        )
        self.pipe = WanVACEPipeline.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
        )
        self.pipe.vae.to(dtype=torch.float32)
        self.pipe.vae.enable_tiling()
        self.pipe.enable_model_cpu_offload()

    def infer(self, frames, masks):
        from deploy.vace.wan_inference import reconstruct

        return reconstruct(self.pipe, frames, masks)

    def unload_model(self):
        from . import gpu_manager

        self.pipe = None
        if hasattr(self, "previous_limit"):
            import torch

            torch.cuda.set_per_process_memory_fraction(self.previous_limit)
        gpu_manager.release()

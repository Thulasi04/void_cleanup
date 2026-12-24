"""Shared masked Wan inference for local CUDA and the endpoint."""

import base64
import io
from PIL import Image
import torch


def decode(data):
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as img:
        if img.size != (832, 480):
            raise ValueError("Expected 832x480")
        return img.convert("RGB")


def encode(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=97)
    return base64.b64encode(buf.getvalue()).decode()


@torch.inference_mode()
def reconstruct(pipe, frames, masks):
    n = len(frames)
    video = list(map(decode, frames))
    mask = list(map(decode, masks))
    length = max(5, 1 + 4 * ((n + 2) // 4))
    outputs = pipe(
        video=video + [video[-1]] * (length - n),
        mask=mask + [mask[-1]] * (length - n),
        prompt="A realistic continuous video of the same scene, natural background and uninterrupted motion consistent with the visible surroundings.",
        negative_prompt="ghosting, duplicated objects, flicker, distorted geometry",
        width=832,
        height=480,
        num_frames=length,
        num_inference_steps=30,
        generator=torch.Generator(device="cpu").manual_seed(42),
        output_type="pil",
    ).frames[0]
    return [encode(img) for img in outputs[:n]]

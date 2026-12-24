"""Single GPU worker for protected Hugging Face Inference Endpoints."""

import os
from wan_inference import reconstruct
from threading import Lock
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from diffusers import WanVACEPipeline

app = FastAPI()
lock = Lock()
pipe = WanVACEPipeline.from_pretrained(
    os.getenv("MODEL_DIR", "/repository"), torch_dtype=torch.bfloat16
)
pipe.vae.to(dtype=torch.float32)
pipe.vae.enable_tiling()
pipe.enable_model_cpu_offload()


class Batch(BaseModel):
    frames: list[str] = Field(min_length=1, max_length=17)
    masks: list[str] = Field(min_length=1, max_length=17)


@app.get("/health")
def health():
    return {"ready": True}


@app.post("/")
@torch.inference_mode()
def predict(batch: Batch):
    n = len(batch.frames)
    if n != len(batch.masks):
        raise HTTPException(422, "Frame and mask counts differ")
    with lock:
        return {"frames": reconstruct(pipe, batch.frames, batch.masks)}

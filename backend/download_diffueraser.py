"""Download the official inference components into the pinned checkout."""
from pathlib import Path
import subprocess
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1] / "models/diffueraser/weights"
for repo, name, patterns in (
    ("lixiaowen/diffuEraser", "diffuEraser", ["brushnet/*", "unet_main/*"]),
    ("wangfuyun/PCM_Weights", "PCM_Weights", ["sd15/pcm_sd15_smallcfg_2step_converted.safetensors"]),
    ("stabilityai/sd-vae-ft-mse", "sd-vae-ft-mse", ["config.json", "diffusion_pytorch_model.bin"]),
    ("stable-diffusion-v1-5/stable-diffusion-v1-5", "stable-diffusion-v1-5",
     ["model_index.json", "feature_extractor/*", "scheduler/*", "tokenizer/*",
      "text_encoder/config.json", "text_encoder/pytorch_model.bin",
      "safety_checker/config.json", "safety_checker/pytorch_model.bin"]),
):
    snapshot_download(repo, local_dir=root / name, allow_patterns=patterns)

(root / "propainter").mkdir(exist_ok=True)
for file in ("ProPainter.pth", "raft-things.pth", "recurrent_flow_completion.pth"):
    path = root / "propainter" / file
    if not path.exists():
        part = path.with_suffix(".part")
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", part,
                        "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/" + file], check=True)
        part.replace(path)

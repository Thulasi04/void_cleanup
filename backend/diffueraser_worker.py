"""Run from the studio checkout on a CUDA host, locally or through SSH."""
import json
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/diffueraser"
PYTHON = os.getenv("DIFFUERASER_PYTHON") or str(MODEL / ".venv/bin/python")
FILES = ("video.mp4", "mask.mp4", "request.json")


def missing():
    if not (MODEL / "run_diffueraser.py").is_file() or not Path(PYTHON).is_file():
        return "Install DiffuEraser and its Python environment."
    for name in (
        "diffuEraser/brushnet/config.json", "diffuEraser/unet_main/config.json",
        "stable-diffusion-v1-5/tokenizer/vocab.json",
        "stable-diffusion-v1-5/tokenizer/merges.txt",
        "stable-diffusion-v1-5/scheduler/scheduler_config.json",
        "stable-diffusion-v1-5/feature_extractor/preprocessor_config.json",
        "stable-diffusion-v1-5/model_index.json", "sd-vae-ft-mse/config.json",
        "PCM_Weights/sd15/pcm_sd15_smallcfg_2step_converted.safetensors",
        "propainter/ProPainter.pth", "propainter/raft-things.pth",
        "propainter/recurrent_flow_completion.pth",
    ):
        if not (MODEL / "weights" / name).is_file():
            return f"Missing DiffuEraser weights/{name}"
    for name in ("diffuEraser/brushnet", "diffuEraser/unet_main", "sd-vae-ft-mse",
                 "stable-diffusion-v1-5/text_encoder", "stable-diffusion-v1-5/safety_checker"):
        if not any(f.stat().st_size > 1024 for f in (MODEL / "weights" / name).glob("*")
                   if f.suffix in (".bin", ".safetensors")):
            return f"Missing model tensors in weights/{name}"
    return ""


def align_prior(prior, aligned, rate):
    # OpenCV mp4v may round fractional FPS. Assign one timestamp per input
    # frame to satisfy the reference implementation's exact FPS check.
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-r", rate,
                    "-i", prior, "-c:v", "libx264", "-crf", "0", aligned], check=True)


def validate_prior(path, count, rate):
    # ProPainter can work at a smaller spatial resolution. DiffuEraser
    # resizes the prior, but needs one decoded frame per source frame.
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "json", path,
    ])
    streams = json.loads(probe)["streams"]
    if (not streams or streams[0].get("nb_read_frames") != str(count)
            or Fraction(streams[0]["avg_frame_rate"]) != Fraction(rate)):
        raise ValueError("ProPainter prior does not match the source frame count or FPS.")


def infer(folder, frames, progress=None):
    reason = missing()
    if reason:
        raise RuntimeError(reason)
    command = [PYTHON, ROOT / "backend/diffueraser_infer.py", folder]
    with subprocess.Popen(command, cwd=MODEL, stdout=sys.stderr) as proc:
        end = time.monotonic() + 7200
        previous = ""
        while proc.poll() is None:
            if time.monotonic() > end:
                proc.kill()
                raise RuntimeError("DiffuEraser timed out after two hours.")
            if progress and (folder / "stage").exists():
                stage = (folder / "stage").read_text()
                if stage and stage != previous:
                    progress(stage)
                    previous = stage
            time.sleep(0.4)
    metrics = folder / "metrics.json"
    if not metrics.exists():
        raise RuntimeError("DiffuEraser worker stopped. Check PyTorch installation and GPU logs.")
    info = json.loads(metrics.read_text())
    if proc.returncode or info.get("error"):
        raise RuntimeError(info.get("error", "DiffuEraser inference failed"))
    return folder / "diffueraser_result.mp4"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as stream:
        folder = Path(tmp)
        shutil.copyfileobj(sys.stdin.buffer, stream)
        with zipfile.ZipFile(stream) as archive:
            for name in FILES:
                with archive.open(name) as src, (folder / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        with zipfile.ZipFile(sys.stdout.buffer, "w") as archive:
            try:
                result = infer(folder, int(sys.argv[1]))
                archive.write(result, result.name)
                archive.write(folder / "metrics.json", "metrics.json")
            except Exception as exc:
                archive.writestr("metrics.json", json.dumps({"error": str(exc)}))

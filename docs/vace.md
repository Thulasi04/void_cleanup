# Native Wan2.1 VACE 1.3B

The editor uses the [Wan-AI checkpoint](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4), [official Wan inference](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/vace.py) and the [VACE masked-video input convention](https://github.com/ali-vilab/VACE/blob/48eb44f1c4be87cc65a98bff985a26976841e9f3/UserGuide.md). The paid 14B endpoint remains a separate engine. Local 1.3B has no fallback. Its GPU path has not been verified on the office machine.

## Mac

For a new checkout install Git, uv, curl, shasum, Node 22.12+ with npm, FFmpeg with libx264 and ffprobe. Run `./setup.sh` and `./start-mac.command`. Open [Studio](http://127.0.0.1:8001). Existing installations can rebuild with `(cd frontend && npm run build)` and restart the backend. Mask tracking runs on CPU. An unavailable NVIDIA GPU gives an error when testing.

To repeat the native processor and UI tests without CUDA, run the following in the project root with Chrome installed and the Mac server running.

```sh
./setup-vace.sh source
uv pip install --python .venv/bin/python --no-deps eva-decord==0.6.1
SAM_DEVICE=cpu .venv/bin/python -m pytest backend -q
DIFF_MAC=1 node frontend/smoke.mjs
```

The processor test uses Wan's VaceVideoProcessor on a moving synthetic mask. It verifies decoded frame indices, geometry, mask polarity and grey conditioning. It does not call the generative model.

## RTX 5090 office installation

Use Linux x86-64 or WSL2 with the NVIDIA GPU exposed, a compatible driver, build tools, the CUDA 12.8 toolkit including nvcc for FlashAttention builds, and the Mac section's command-line tools. On Ubuntu, shasum comes from libdigest-sha-perl. Use a fresh extracted source directory on the Linux filesystem. Do not transfer a Mac environment. Reserve room for about 19.1 GB of checkpoints, Python packages, build caches and temporary video frames. T5 runs on host memory.

```sh
cd void_cleanup
chmod +x setup.sh setup-vace.sh start.sh
nvidia-smi
nvcc --version
./setup.sh office
./setup-vace.sh
./start.sh
```

The office setup installs SAM 2.1 and the editor. The second script pins Wan2.1, prepares models/Wan2.1/.venv with Python 3.11, PyTorch 2.7.0 and torchvision 0.22.0 from cu128, installs backend/vace-requirements.txt and FlashAttention 2.8.3, checks imports and downloads missing weights. These are candidate versions for [PyTorch Blackwell support](https://pytorch.org/blog/pytorch-2-7/). Linux package metadata resolution on Mac cannot verify the CUDA build, FlashAttention kernels or GPU inference.

Default checkpoint directory is models/Wan2.1-VACE-1.3B. To override it, export VACE_MODEL_DIR before setup and startup, e.g. `export VACE_MODEL_DIR=/data/wan-vace-1.3b`. If you use .env for the editor, export the same value in the terminal for the installer. Run `models/Wan2.1/.venv/bin/python backend/wan_files.py` to verify and repair downloads. The editor also offers Download VACE weights when the isolated environment exists. Each job verifies sizes and upstream file digests against backend/wan_manifest.json. Inference never downloads weights or sends footage to Hugging Face.

## First real test

Open [the office editor](http://127.0.0.1:8000) and use a short, constant-rate clip.

1. Select VACE 1.3B · Local CUDA. Choose 832 × 480. Click the subject and choose Track Mask. Scrub frames, inspect the overlay, correct the selection and retrack. Choose Confirm Mask.
2. Review the editable prompt. The default is the requested removal instruction. A description of the unobstructed scene is also worth testing.
3. Click Test VACE. The test uses up to 17 consecutive frames near a visible mask. Wait for the output to decode and review the silent preview, frame count, GPU, available and peak allocated VRAM, load time and inference time.
4. Click Run VACE to process the full clip. Play and compare, then Export MP4. Check object boundaries, audio sync and long-shot window seams. Test success cannot guarantee a full clip fits in 32 GB.

For a command-line acceptance test with the server running, use a second terminal from the project root. The commands create a 17-frame synthetic input and aligned binary mask, request real native inference and check every decoded output frame. Each starts a separate GPU job. Inspect the printed video URL to judge quality.

```sh
.venv/bin/python -m backend.check_wan
.venv/bin/python -m backend.check_wan --full
```

## Processing details

SAM 2.1 outputs white selections on black, indexed against the editor's constant-rate frames. The original upload is retained. The adapter fits video and mask into the same padded canvas, uses nearest-neighbor mask scaling, fills missing video pixels with grey 127 and sends white generation areas on black to Wan. Both streams are checked for count, geometry, FPS and timestamps. The [1.3B size list](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/configs/__init__.py) limits custom choices to 832 × 480 and 480 × 832. Original aspect ratio chooses the matching orientation and pads without stretching.

The GPU worker invokes WanVace.prepare_source with the paired MP4s and no reference images. It checks actual frame IDs and tensor shapes before calling generate with the supplied prompt, UniPC, 50 steps, shift 16, guidance 5 and offloading enabled. One model serves all windows of a job. Windows hold up to 81 frames. Repeated final frames satisfy the 4n+1 constraint and are discarded. Windows without selections retain original frames. Separate windows can differ in appearance. Predictions are cropped back to source coordinates and composited only inside selected pixels before encoding. The editor reattaches source audio when present and verifies full output timing. Variable-rate footage is normalized during import.

## API

- GET /api/system returns hardware, free memory, wan installation status, directory, missing files, default prompt and vace_local_warning. File presence is a preliminary check.
- POST /api/vace/download starts verified download or repair.
- POST /api/video/upload and existing /api/segmentation/select, /update-mask and /propagate routes create tracked masks. External aligned binary masks can use the existing multipart /api/diffueraser/import endpoint.
- POST /api/mask/confirm takes video_id and objects. Include its confirmation token in subsequent requests. Editing masks or restarting invalidates confirmation.
- POST /api/vace/test and POST /api/cleanup/process use the JSON below. Supply the actual IDs. The full render requires pipeline vace_local.
- GET /api/cleanup/status/{job} or WebSocket /api/ws/{job} reports progress. POST /api/jobs/{job}/cancel cancels queued or active native jobs before final encoding. Temporary inputs are scoped to one job.
- Results contain metrics and url. GET /api/video/sample/{video_id}/{job} retrieves a test. GET /api/video/export/{video_id}?job={job} retrieves the full MP4.

```json
{
  "pipeline": "vace_local",
  "video_id": "<upload ID>",
  "objects": [1],
  "confirmation": "<confirmation token>",
  "frame": 0,
  "width": 832,
  "height": 480,
  "prompt": "A quiet street with a continuous brick wall and natural daylight."
}
```

## Troubleshooting

- Verify nvidia-smi, nvcc, the active CUDA toolkit and both Python environments if imports or kernels fail. If a FlashAttention build exhausts RAM, retry with `MAX_JOBS=1 ./setup-vace.sh`.
- Close other GPU workloads on OOM. Retry a short clip. The worker exits after completion, cancellation, failure or its four-hour timeout. Full renders retain source files. No resolution or model is silently substituted.
- If mask alignment fails, regenerate the track from the same clip or export aligned constant-rate binary masks. A quadmask has different semantics.
- ProPainter reuses the DiffuEraser environment and weights. Install with ./setup-diffueraser.sh. Netflix VOID uses the existing Pass 1 service and quadmask preparation, needs its own checkout and weights under models/void and supports VOID_PYTHON. Its existing 40 GB VRAM guard excludes the 32 GB office GPU. Neither additional engine was GPU-tested here.

# SAM 2.1 and DiffuEraser

## Removal pipeline

Choose DiffuEraser once. SAM 2.1 tracks the selection. After you confirm the mask, both Test Resolution and Run DiffuEraser run ProPainter on the aligned source and mask. The worker checks the reconstructed prior’s frame count and FPS. DiffuEraser receives the same source, the same mask and the aligned prior. The editor blends the refined frames into the original footage with a three-pixel outer feather. Choosing ProPainter separately stops after the initial reconstruction.

## Mac development

Use Git, uv, Node 22.12+ with npm, curl, shasum, and FFmpeg with ffprobe and libx264. From the project root run the following commands. Skip setup when the environment, weights and built frontend are current.

```sh
./setup.sh
./start-mac.command
```

Open [the Mac editor](http://127.0.0.1:8001). Restart the server after backend changes. Rebuild the UI with `(cd frontend && npm run build)`. The desktop launcher reuses an existing server. Keep DIFFUERASER_SSH_HOST empty for local development.

The Mac path uses real CPU SAM 2.1. Review tracks, edit masks and confirm them. Test Resolution reports “GPU testing requires the NVIDIA office machine.” There is no simulated success path in the application. Tests isolate GPU calls with fixtures. From the project root, run `.venv/bin/python -m pytest backend -q`. With Chrome installed and a fresh Mac server running, run `(cd frontend && DIFF_MAC=1 npm test)`. This also tests the separate LaMa path and comparison slider.

## Office setup on Linux or WSL2

Use the current source snapshot, including the new files. Extract it into a fresh Linux directory, ideally under your home directory. Keep the Mac virtual environments, storage, model folders and .env out of the copy. These instructions assume a single NVIDIA GPU visible to Linux, a current compatible driver, Python managed by uv and a working outbound internet connection. Native Windows batch setup is outside this workflow.

1. Check the RTX 5090 is visible in the target terminal with `nvidia-smi`. Install Git, curl, uv, Node.js 22.12+ with npm, FFmpeg with libx264, ffprobe and shasum (libdigest-sha-perl on Ubuntu). Allow ample disk space for two CUDA environments, downloaded models and temporary frames.
2. Run the following commands from the extracted project root. Stop at any failed step. Do not activate a separate virtual environment.

```sh
chmod +x setup.sh setup-diffueraser.sh start.sh
nvidia-smi
./setup.sh office
./setup-diffueraser.sh
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.mem_get_info())'
models/diffueraser/.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(), torch.cuda.get_arch_list())'
./start.sh
```

3. Open [the office editor](http://127.0.0.1:8000). Leave DIFFUERASER_SSH_HOST and DIFFUERASER_PYTHON unset. Run one API worker. The app serializes jobs, releases SAM 2.1 before inference, and runs the two model stages in a separate process. The editor waits up to two hours for local inference.
4. Check the displayed GPU name and free VRAM. A working PyTorch probe and installed files are prerequisites. Only a completed model run verifies the pipeline.

### What setup installs

* `./setup.sh office` creates the main Python 3.11 environment, installs the API and SAM 2.1, downloads the official SAM 2.1 Hiera Tiny checkpoint and LaMa, and builds the React app. The optional compiled SAM 2.1 hole-filling extension is disabled. The existing VACE setup is separate.
* `./setup-diffueraser.sh` pins [DiffuEraser 8e6f279](https://github.com/lixiaowen-xw/diffueraser/tree/8e6f279ac7531e27ad1849c6f8dab5372a8597e7) under models/diffueraser and creates its own .venv. The upstream instructions use Python 3.9.19, torch 2.3.1, torchvision 0.18.1 and torchaudio 2.3.1. For Blackwell the **candidate** setup uses Python 3.11, torch 2.7.0, torchvision 0.22.0 and torchaudio 2.7.0 from cu128. See [PyTorch Blackwell support](https://pytorch.org/blog/pytorch-2-7/) and the [official wheel combinations](https://pytorch.org/get-started/previous-versions/). The remaining upstream pins are in backend/diffueraser-requirements.txt with Hub and PyArrow constraints for older dependencies. Linux package resolution was checked on Mac. CUDA wheel installation, model imports and 5090 execution still require office verification.
* The script tests CUDA and imports the upstream entry point before downloading weights. The downloader reads [DiffuEraser](https://huggingface.co/lixiaowen/diffuEraser), [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse), [PCM SD15 two-step](https://huggingface.co/wangfuyun/PCM_Weights/tree/main/sd15) and [ProPainter](https://github.com/sczhou/ProPainter/releases/tag/v0.1.0). Review the [ProPainter license](https://github.com/sczhou/ProPainter/blob/main/LICENSE) and model terms before use.
* Retry weights with `models/diffueraser/.venv/bin/python backend/download_diffueraser.py`. For manual installation use the [official directory tree](https://github.com/lixiaowen-xw/diffueraser#prepare-pretrained-models) under models/diffueraser/weights. The folders are diffuEraser/{brushnet,unet_main}, stable-diffusion-v1-5, sd-vae-ft-mse, PCM_Weights/sd15 and propainter. The training motion adapter is unnecessary. Rerun setup.sh office if models/sam2/checkpoints/sam2.1_hiera_tiny.pt is missing.

## First GPU test checklist

- [ ] Upload a short clip of at least 22 frames, preferably 2–3 seconds with a clearly visible moving object. Choose DiffuEraser in GPU & Pipeline.
- [ ] Pause on the object, add positive and negative clicks, choose Track Mask and scrub the timeline. Check the overlay on the first, middle and last frames. Correct and retrack if needed. Confirm Mask applies to the included tracks. Edits or retracking require confirmation again.
- [ ] Start at **640 × 360**. Click Test Resolution and wait for Passed. Inspect the separate sample. Record GPU, free and total memory, peak PyTorch allocation, time, dimensions and frame count. The test uses 22–24 consecutive frames near a visible selection. It cannot predict memory use for every full clip.
- [ ] Test **960 × 540** only after the baseline passes on this confirmation. The app pads to 960 × 544 for the model and removes the padding during reconstruction.
- [ ] **1280 × 720** is optional. The [upstream estimate](https://github.com/lixiaowen-xw/diffueraser#main-inference) is 33 GB for its example. It may exceed 32 GB. Close other GPU applications first. No size is guaranteed.
- [ ] For **Custom Resolution**, use whole numbers from 64 to 1920 with the longer side at least 256. The image fits within the target preserving aspect ratio, with black borders and padding to multiples of eight. Nearest-neighbor masks use identical geometry. The app never lowers the selected target after an error.
- [ ] Choose a successful size, run DiffuEraser, play the result, drag Compare, then Export MP4. Check sync, edges, duration and original audio. The source file stays in storage. The app uses its existing constant-rate frame extraction, so variable-rate timestamps are normalized.

The worker calls the official Propainter.forward and DiffuEraser.forward with the reference two-step settings. It releases the prior model before loading diffusion. Both inputs use the same frame rate and frame indices. FFmpeg corrects rounding in ProPainter timestamps. The final export composites the repair inside the tracked region with a three-pixel margin at source size. A test preview is silent and does not replace the latest full export. GPU peak is allocated PyTorch tensor memory in the worker, excluding driver overhead and other applications.

## API

The running server exposes [interactive API documentation](http://127.0.0.1:8000/docs). Use the Mac port 8001 when developing locally.

| Method and route | Request and result |
| --- | --- |
| POST /api/video/upload | Multipart file. Returns video_id and clip metadata. |
| POST /api/segmentation/select | JSON with video_id, object_id, zero-based frame, positive and negative arrays of pixel pairs. Returns overlay mask URLs. |
| POST /api/segmentation/update-mask | Same identifiers and a base64 PNG mask. |
| POST /api/segmentation/propagate | Same identifiers. Returns job_id. |
| POST /api/diffueraser/import | Alternative multipart video_file and mask_file. Use an aligned CFR binary mask MP4 with white removal pixels and black background. Returns video_id and objects [1]. Quadmasks have different polarity and are unsuitable here. |
| POST /api/diffueraser/confirm | JSON with video_id and objects, for example [1]. Returns confirmation for that mask version. |
| POST /api/diffueraser/test | JSON with video_id, objects, confirmation, frame, width and height. Returns job_id. |
| POST /api/diffueraser/process | Same body for full processing. The existing cleanup route also enforces confirmation for pipeline diffueraser. |
| GET /api/cleanup/status/{job} | State, message and successful result containing url and metrics. WebSocket /api/ws/{job} sends updates. |
| GET /api/diffueraser/sample/{video_id}/{job} | Silent sample MP4. |
| GET /api/video/export/{video_id}?job={job} | Full clean MP4 stored at storage/{video_id}/{job}/clean.mp4. |

## Troubleshooting

* **No CUDA or kernel image**. Verify nvidia-smi in Linux or WSL2 and both Python probes. Check the selected wheel and driver before changing packages. A 5090 should report capability (12, 0). Check that the wheel includes sm_120. The app does not silently switch to another model.
* **Missing dependency or weights**. Check the backend logs, rerun setup-diffueraser.sh, and verify that both environments are separate. For access errors, review provider terms and authenticate on the GPU host as appropriate. Never commit tokens.
* **Out of memory**. Close GPU applications, check free VRAM again, select a smaller size explicitly and retry on a shorter clip. A process killed by the OS may leave no peak metric. The app discards partial results.
* **Confirmation expired**. Confirm again after edits, changing the selected tracks or restarting the server. Job and confirmation records are held in memory.
* **Mask mismatch**. Re-export an external binary mask at exactly the clip dimensions, frame count and constant FPS. Check the preview for rotated or variable-frame-rate inputs.
* **Optional SSH mode**. For remote execution place this same source in ~/void_cleanup on a trusted GPU host, install the worker there, verify its host key and configure a noninteractive SSH alias. Put DIFFUERASER_SSH_HOST=your-alias in the editor .env and restart. Tests and renders send silent frames and masks to that machine. Hardware polling shows the editor host. Completed metrics report the remote GPU. The local office workflow avoids this extra dependency.

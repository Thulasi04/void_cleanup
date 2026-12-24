# VFX Cleanup Studio

Automatic runs SAM 2.1 Tiny with FGT or LaMa locally without credentials. Optional VACE processing requires a protected cloud endpoint. HANDOFF.md and docs/previous-build.md describe the previous build.

## Installation

Install Git, uv, Node.js with npm, FFmpeg with FFprobe, curl and shasum. Run from the project root. Setup downloads model weights and builds the editor.

On Mac, run these commands and open http://127.0.0.1:8001.

```sh
./setup.sh
./start-mac.command
```

On NVIDIA Linux or WSL2 with a working CUDA driver, use the following commands and open http://127.0.0.1:8000. Setup defaults to the cu128 PyTorch index. Override TORCH_CUDA_INDEX if needed. Retry an interrupted FGT install with ./setup-fgt.sh.

```sh
./setup.sh cuda
TEST_FGT=cuda .venv/bin/python -m pytest backend/test_pipeline.py -q
./start.sh
```

The CUDA test requires actual FGT output. A fallback fails this test. Run one backend worker so that GPU jobs stay serialized and share the memory failure flag.

## Processing a shot

1. Upload a short clip. FFprobe reads timing and dimensions. The backend keeps the source, extracted frames and object masks separately.
2. Click the target and confirm tracking. SAM 2.1 Tiny propagates masks. For difficult shots, disable automatic removal, inspect the overlap frames and erase any visible passing car from the removal mask. Paint missing parts of the target and render from the corrected masks.
3. Auto releases SAM and checks PyTorch CUDA execution, memory and installed FGT files. Manual FGT selection keeps these checks. The first real window tests model loading and inference.
4. [Official FGT](https://github.com/hitachinsk/FGT) runs RAFT, LAFC and FGT in an isolated process per overlapping window. The adapter pads scaled inputs to 432 × 256, trims context frames and restores the repair to source coordinates. Reloading weights costs time. Inspect window boundaries and fine details.
5. On Mac, unsupported hardware or FGT failure, LaMa ONNX fills each masked frame on CPU. Optional optical flow stabilization can reduce flicker. Inspect fast motion for ghosting. Neither path guarantees recovery of hidden detail.
6. FFmpeg assembles a preview and export at source dimensions and nominal frame rate with the first audio track when present. Variable frame timing is normalized to constant frame rate. Review synchronization on variable-rate clips.

## Operations

GET /api/system reports hardware and candidate pipeline. POST /api/cleanup/process takes video_id, objects, pipeline (auto, fgt, fgt_cpu, e2hq, lama, vace_local or vace) and temporal (boolean). Implementation lives under backend/app/services. Start with pipeline_selector.py for routing and gpu_manager.py for memory checks.

Set environment variables before startup. Defaults are initial safety settings, not measured RTX 5090 requirements.

| Variable | Default | Purpose |
| --- | ---: | --- |
| FGT_MIN_TOTAL_GIB | 20 | Minimum device capacity |
| FGT_MIN_FREE_GIB | 16 | Minimum available memory |
| FGT_RESERVE_GIB | 4 | Target free headroom |
| FGT_WINDOW | 12 | Frames per window |
| FGT_CONTEXT | 2 | Context frames |
| FGT_TIMEOUT_SECONDS | 900 | Worker timeout |

Memory monitoring cannot guarantee a hard cap. A failed window discards partial output and starts LaMa from frame zero. A confirmed memory failure disables FGT until backend restart. Free GPU memory or reduce the window before restarting.

Run `.venv/bin/python -m pytest backend -q` for local tests. With FGT installed, set TEST_FGT=cpu to exercise upstream inference without CUDA. This diagnostic does not measure GPU memory. Run `node frontend/smoke.mjs` against the Mac server with Chrome installed.

## Optional Hugging Face VACE 14B

Only explicit VACE selection sends footage off the machine. It sends overlapping windows of up to 17 full frames scaled and padded to 832 × 480 with masks. Audio stays local. The editor copies generated pixels inside the mask and restarts with LaMa on failure. Inspect seams between windows and fast motion. Use footage approved for cloud processing.

1. Build the GPU container from the project root on a Docker host. Replace the registry path with your own and publish the image to a registry accessible to Hugging Face.

   ```sh
   docker buildx build --platform linux/amd64 -t REGISTRY/ACCOUNT/vace:1 --push deploy/vace
   ```

2. Create a [protected dedicated endpoint](https://endpoints.huggingface.co/) for [Wan-AI/Wan2.1-VACE-14B-diffusers](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-diffusers) with this [custom container](https://huggingface.co/docs/inference-endpoints/guides/custom_container). Use a BF16 NVIDIA GPU with ample host RAM for CPU offload. Set port 80, health route /health and inference route /. Weights load from /repository. GPU hosting is billed. This container still needs live validation.
3. In the project .env file set HF_TOKEN to a fine-grained token with access to call the endpoint and HF_ENDPOINT_URL to its HTTPS base URL ending in .endpoints.huggingface.cloud. Keep tokens out of source control.
4. Restart the backend. Select Wan VACE 14B in Pipeline, then test a short clip. Check the method shown under Cleanup Result to confirm the cloud job completed. A successful local fallback is labeled LaMa.

## Free manual video cleanup

- **FGT · Local CPU** works on the Mac with the FGT assets installed. On a fresh Mac run `./setup-fgt.sh` after setup. Start with a short shot of at least five frames. Inference can take minutes. Automatic keeps LaMa on the Mac.
- **VACE 1.3B · Local CUDA** uses the public Wan-AI/Wan2.1-VACE-1.3B-diffusers weights. CUDA setup installs the libraries. Existing CUDA installs can run `uv pip install -r backend/vace-requirements.txt` and restart. The first job downloads weights to the Hugging Face cache. An optional HF_TOKEN in .env authenticates downloads. No endpoint, footage upload or inference fee is involved. Allow several GB of disk space and enough host RAM for model offload.
- VACE requires BF16 CUDA and at least 16 GiB free VRAM by policy. The PyTorch allocation budget leaves 4 GiB headroom at load time. This cannot prevent all out-of-memory failures. Check the result label for LaMa fallback. RTX 5090 validation is pending.

## Optional E2FGVI-HQ on Mac

[MCG-NKU E2FGVI](https://github.com/MCG-NKU/E2FGVI) is licensed under CC BY-NC 4.0. Obtain permission before commercial use. This optional adaptation is excluded from Automatic. Install after the regular setup with `./setup-e2fgvi.sh`. The script pins the upstream code, generates CPU-compatible imports and verifies the [public checkpoint](https://huggingface.co/ZhihaoLI/E2FGVI-HQ) by SHA-256. No token or endpoint is needed.

Select **E2FGVI-HQ · Research CPU** and render from tracked masks. Check the result label for any fallback to LaMa. The adapter uses TorchVision deformable convolution, loads SPyNet from the generator checkpoint and processes up to six frames at once. A fixed crop covers all selected masks plus surrounding context. Crops above 540 × 540 are scaled proportionally to fit before inference. Output retains source dimensions. Inspect fine edges, moving subjects and four-frame window boundaries. Run `.venv/bin/python -m pytest backend/test_e2.py -q` to check the integration.

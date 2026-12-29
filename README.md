# VFX Cleanup Studio

For the SAM 2.1 and DiffuEraser workflow, see the [RTX 5090 setup and test checklist](docs/diffueraser.md).

Automatic runs SAM 2.1 Tiny with LaMa locally without credentials. VACE 1.3B runs on an NVIDIA GPU. The separate 14B option uses a protected cloud endpoint. HANDOFF.md and docs/previous-build.md describe the previous build.

## Installation

Install Git, uv, Node.js with npm, FFmpeg with FFprobe, curl and shasum. Run from the project root. Setup downloads model weights and builds the editor.

On Mac, run these commands and open http://127.0.0.1:8001.

```sh
./setup.sh
./start-mac.command
```

On NVIDIA Linux or WSL2 with a working CUDA driver, use the following commands and open http://127.0.0.1:8000. Setup defaults to the cu128 PyTorch index. Override TORCH_CUDA_INDEX if needed.

```sh
./setup.sh cuda
./start.sh
```

Run one backend worker to serialize GPU jobs.

## Optional SAM 2.1 Hiera Large checkpoint

After setup, run `./download-sam2-large.sh` to download the [official Large checkpoint](https://huggingface.co/facebook/sam2.1-hiera-large) into `models/sam2/checkpoints/`. The script checks SHA-256 and reuses an existing verified file. The editor continues to use Tiny.

## Processing a shot

1. Upload a short clip. FFprobe reads timing and dimensions. The backend keeps the source, extracted frames and object masks separately.
2. Click the target and confirm tracking. SAM 2.1 Tiny propagates masks. For difficult shots, disable automatic removal, inspect the overlap frames and erase any visible passing car from the removal mask. Paint missing parts of the target and render from the corrected masks.
3. Automatic releases SAM 2.1 and runs LaMa locally. Optional optical flow stabilization can reduce flicker.
4. FFmpeg assembles a preview and export at source dimensions and nominal frame rate with the first audio track when present. Variable frame timing is normalized to constant frame rate. Review synchronization on variable-rate clips.

## Operations

GET /api/system reports hardware and candidate pipeline. POST /api/cleanup/process takes video_id, objects, pipeline (auto, diffueraser, lama, void, propainter, vace_local or vace) and temporal (boolean). Implementation lives under backend/app/services. Start with pipeline_selector.py for routing and gpu_manager.py for memory checks.

Run `.venv/bin/python -m pytest backend -q` for local tests. Run `node frontend/smoke.mjs` against the Mac server with Chrome installed.

## Optional Hugging Face VACE 14B

The paid VACE 14B option sends footage to the configured endpoint. It sends overlapping windows of up to 17 full frames scaled and padded to 832 × 480 with masks. Audio stays local. The editor copies generated pixels inside the mask and restarts with LaMa on failure. Inspect seams between windows and fast motion. Use footage approved for cloud processing.

1. Build the GPU container from the project root on a Docker host. Replace the registry path with your own and publish the image to a registry accessible to Hugging Face.

   ```sh
   docker buildx build --platform linux/amd64 -t REGISTRY/ACCOUNT/vace:1 --push deploy/vace
   ```

2. Create a [protected dedicated endpoint](https://endpoints.huggingface.co/) for [Wan-AI/Wan2.1-VACE-14B-diffusers](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-diffusers) with this [custom container](https://huggingface.co/docs/inference-endpoints/guides/custom_container). Use a BF16 NVIDIA GPU with ample host RAM for CPU offload. Set port 80, health route /health and inference route /. Weights load from /repository. GPU hosting is billed. This container still needs live validation.
3. In the project .env file set HF_TOKEN to a fine-grained token with access to call the endpoint and HF_ENDPOINT_URL to its HTTPS base URL ending in .endpoints.huggingface.cloud. Keep tokens out of source control.
4. Restart the backend. Select Wan VACE 14B in Pipeline, then test a short clip. Check the method shown under Cleanup Result to confirm the cloud job completed. A successful local fallback is labeled LaMa.

## Native Wan2.1-VACE-1.3B

See the [office installation, real inference test and API guide](docs/vace.md). On the NVIDIA host run `./setup.sh office`, `./setup-vace.sh` and `./start.sh`. Select **VACE 1.3B · Local CUDA**, track and confirm a mask, then use **Test VACE**. A successful test requires actual generated frames. The 5090 path awaits hardware verification.

## Download a quadmask

Upload a clip, pause on a frame where the subject is visible, then click or paint the subject. Choose **Generate Quadmask** and wait for **Download Quadmask MP4**. Tracking covers the whole clip, including frames before the selection. This action skips cleanup and uses every visible track with a selection. Hide unwanted tracks before generating.

For local effects, add a separate object, select its shadow or reflection and check **Affected region** on that track. With only a primary selection the local output is black and white. The silent lossless H.264 RGB file uses equal channels to preserve greyscale values exactly. Black (0) is the subject, 63 is overlap, 127 is an effect and white (255) is background. Frame zero omits effect-only grey following VOID's convention. Some players lack H.264 RGB support. Use FFmpeg or OpenCV to read the original values.

Optional **Detect effects with Gemini + SAM3** sends scene imagery and mask information to Gemini. Install the VOID checkout under models/void with VLM-MASK-REASONER, and configure GEMINI_API_KEY, GEMINI_MODEL and VLM_PYTHON (absolute interpreter path with the reasoner dependencies, including openai and SAM3 with model access) in the root .env. Restart the backend. Local export does not require these extras.

## DiffuEraser

Select **Pipeline → DiffuEraser · GPU**. Click the object, choose **Track Mask**, review the overlay and correct it with the brush, eraser or point tools. Track again after changing prompts. Select the desired tracks with **Include in cleanup** and click **Confirm Mask**. Start with **Test Resolution** at 640 × 360. A short test produces a separate silent sample. **Run DiffuEraser** processes the full clip. Review **Compare** and choose **Export MP4**.

Mac development uses real SAM 2.1 on CPU. DiffuEraser requires an NVIDIA environment. Its test and final render never substitute another model. The office configuration has not yet been verified on a 5090. See [installation, dependencies, API and troubleshooting](docs/diffueraser.md).

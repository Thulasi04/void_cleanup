# VOID Cleanup Studio

## Mac M4 quick start

Double-click **start-mac.command** in Finder and keep its Terminal window open. It opens http://127.0.0.1:8001. Import a short fixed-camera shot, click a subject and press **Confirm & remove**. The cleaned view opens automatically. Choose Compare to check it alongside the original. Disable it for mask-only tracking.

SAM 2.1 runs on CPU. Local cleanup uses visible background from other frames. For persistently hidden areas it matches nearby texture and structural edges, then samples adjacent frames when motion crosses the mask. No cloud or Gemini credentials are required. Optionally use an aligned empty-scene PNG or JPEG at the footage resolution if texture matching leaves artifacts, then click **Render from tracked masks**. Camera motion, changing lighting and moving backgrounds can cause ghosting. Mark shadows separately when needed. This mode does not run VOID or simulate physical interactions. Start with short clips because SAM holds decoded frames in memory.

### Background selection

With a configured Gemini key the Mac editor defaults to Gemini → LaMa for each new upload. Without a key it selects local LaMa when the [Carve ONNX export](https://huggingface.co/Carve/LaMa-ONNX) is installed. Choose LaMa · on Mac and leave edge guidance off for offline use. The application uses real visible background first. For permanently hidden regions, LaMa reconstructs a 512 × 512 crop on CPU. The compositor aligns the result and blends different spatial frequencies separately. Motion sampling is still local. Local fill retains the earlier texture matcher.

Gemini → LaMa sends a single square crop (possibly the whole frame) and its mask to Google when hidden regions require generation. Each render can incur an image fee. Configure GEMINI_IMAGE_MODEL if your account needs another compatible image model. The default is gemini-3.1-flash-lite-image. If image generation fails, the editor automatically uses LaMa and displays the reason in the result panel. A 429 response can indicate quota or rate limits. Choose LaMa directly to avoid another image API call. The separate guidance checkbox can send additional images. Leave it off for offline rendering. Both image methods synthesize a still, so moving cameras, occlusions and changing lighting can still introduce artifacts.

### Optional Gemini edge guidance on Mac

Set GEMINI_API_KEY in the project .env and restart the backend. In the Mac editor, enable **Gemini edge guidance** before Confirm & remove or Render from tracked masks. Every enabled render sends up to four downscaled frames and their selection overlays to Google. API charges may apply. The option resets on a new upload. The server uses gemini-3.1-flash-lite by default, configurable through GEMINI_LOCAL_MODEL. Gemini describes the background and classifies mask edges and surface detail to choose the dilation radius and feathering. SAM tracking and pixel reconstruction stay local. The result panel shows the settings applied. If a request fails, disable guidance and render from the existing tracks. This path does not need SAM 3 or VOID.

## Standard server

Run `./start.sh` and open [the studio](http://127.0.0.1:8000). The working copy already has the frontend build, SAM 2.1 Hiera Tiny, a Python environment and both upstream source trees. On a fresh machine install Git, curl, uv, Node 22.12+ and FFmpeg including FFprobe and libx264, then run `./setup.sh`. For frontend development use `npm run dev` in frontend with FastAPI running.

## Working with shots

1. Import a short clip. Pause and click the subject with Include. Add more points or use Exclude. Brush and Erase save a full mask keyframe. A subsequent point selection on that frame starts a new point mask. Use Pan to drag a zoomed image and click the zoom readout to fit.
2. Confirm & propagate tracks in both directions and starts playback. Under Mask Result, switch between the color overlay and black-and-white mask, or download the selected object's PNG sequence. Correct a frame and rerun tracking as needed. The Masks link exports all active tracks.
3. Add separate tracks for other subjects or affected regions. Visibility controls the overlay. Reset all and Delete detach tracks from the edit.
4. On a configured GPU host, enter a clean scene description before confirming to run VOID after tracking. Leave it empty for masks only. The editor uses manual affected tracks and sends no footage to Gemini. After inference, inspect Original, Cleaned or Compare and download the MP4. Jobs run serially and report actual stage, frame or window completion over WebSocket. Do not refresh during editing. Browser selections and the job registry are in memory.

## NVIDIA host

Use a Linux host with supported NVIDIA drivers, CUDA PyTorch, at least 40 GB VRAM and substantial free RAM and disk. Transfer the project without .venv, storage, models and node_modules, then run from the root:

```sh
./setup.sh cuda
uvx --from huggingface-hub hf download alibaba-pai/CogVideoX-Fun-V1.5-5b-InP --local-dir models/void/CogVideoX-Fun-V1.5-5b-InP
uvx --from huggingface-hub hf download netflix/void-model void_pass1.safetensors --local-dir models/void
.venv/bin/python -c 'import torch; print(torch.cuda.is_available())'
SAM_DEVICE=cuda ./start.sh
```

The default SAM device is CPU. The CUDA installer follows upstream requirements and may require a matching CUDA toolkit for compiled packages. Check /api/system and the terminal for errors. Use SSH port forwarding for a remote server. This single-user service has no authentication, quotas or automatic file deletion. Keep it on loopback. Originals, intermediate files and results remain under storage by clip ID. Clean up old shot folders when finished.

### Optional automatic reasoning

Install [SAM 3](https://github.com/facebookresearch/sam3) following Meta's instructions in its own environment, obtain checkpoint access and authenticate with Hugging Face. In that environment install openai, opencv-python, numpy and Pillow. Set VLM_PYTHON to its absolute Python executable. Set GEMINI_API_KEY in the server environment and set GEMINI_MODEL to an accessible video-capable model if the upstream default gemini-3-pro-preview is unavailable. Restart the server. The separate VOID preparation path is API-only. Set auto to true on /api/cleanup/prepare only for footage cleared for third-party processing. Netflix Stage 2 sends video and mask imagery to Google. Stage 3a uses SAM 3. If the description is empty an extra Gemini request uses the first selected frame and mask. Review generated descriptions and affected regions before relying on the edit. Manual effect tracks are unioned with automatic regions.

## Implementation and limits

- [SAM 2.1](https://github.com/facebookresearch/sam2) and [VOID](https://github.com/netflix/void-model) revisions are pinned in setup.sh. Both repositories and the [VOID weights](https://huggingface.co/netflix/void-model) declare Apache 2.0. Review separate terms for [CogVideoX-Fun](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP), [SAM 3](https://huggingface.co/facebook/sam3), Gemini and the local FFmpeg build before commercial use or redistribution. No exhaustive transitive license audit has been performed.
- Services live in backend/app/services. The selection API uses source pixel coordinates and zero-based frames. The inpainting adapter exposes hardware() and infer(). Replace the engine import in main.py to switch backends. Prepared IDs reference immutable quadmask PNGs and prompt.json. Each window gets input_video.mp4 and quadmask_0.mp4. The upstream reader resamples to 384 × 672, quantizes and inverts masks and pads time internally. The adapter trims padding, restores dimensions and uses source FPS. Independent 197-frame windows may show seams. Optional warped-noise Pass 2 is not integrated.
- Media is decoded to JPEG at the average rational frame rate. Variable frame timing is normalized. The first audio stream is re-encoded to AAC. Odd dimensions receive one pixel of padding for H.264. This is an SDR workflow. No HDR, alpha or timecode round trip. SAM loads all frames into host memory for each request, so long clips can be slow or exhaust RAM.
- Run `.venv/bin/python -m pytest backend` for real CPU tracking, mask and FFmpeg tests. With Chrome installed and the server running, `cd frontend && npm test` exercises import through mask preview and download. These tests do not validate Gemini, SAM 3 or CUDA inference. For GPU acceptance check an upstream sample, actual window outputs, a multi-window clip, audio sync and visual quality. See storage/VIDEO_ID/JOB_ID/inference.log for model diagnostics.

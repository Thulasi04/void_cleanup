> Historical notes for the previous build. Use [the current pipeline guide](README.md) for installation, runtime behavior and testing.

# VOID Cleanup Studio · Engineering handoff

**23 December 2026 · Mac M4 working build**

The editor removes selected objects from short video shots. The artist clicks or paints a selection, confirms tracking, reviews the result and exports an MP4 or individual masks. The best current use case is a fixed camera with a moving or stationary subject. The most important remaining quality issue is preserving a second object as it passes behind the selection.

**Start with the offline Mac path.** SAM 2.1 tracks the selection. Visible frames supply real background pixels. LaMa fills persistent gaps. OpenCV tracks passing objects and blends the repair. FFmpeg exports the shot. The application name also refers to an optional Netflix VOID adapter. The Mac renderer does not run Netflix VOID.

## 1. Run the project

Use the supplied source ZIP or a checkout containing all the files listed below. The ZIP excludes model weights, third-party repositories, user media, environment files and dependencies. Unzip it and open Terminal in the project root.

1. Install Git, curl, uv, Node 22.12 or newer with npm, and FFmpeg with FFprobe and libx264. The installer uses Python 3.11 and shasum. Allow network access for setup.
2. Run the commands below. The setup script downloads the pinned upstream repositories, SAM checkpoint and LaMa weights, installs dependencies and builds the editor.
3. Open the studio at **http://127.0.0.1:8001**. Keep the Terminal window running. Check **/api/system** for model availability and **/docs** for FastAPI's interactive API reference.

```sh
./setup.sh
./start-mac.command
```

**First test.** Leave GEMINI_API_KEY unset. Import a short, non-sensitive shot. Pause, click Include on the subject and use Exclude for unwanted regions. Select **LaMa · on Mac**, turn off Gemini edge guidance, leave removal enabled and press **Confirm & remove**. Check Cleaned and Compare, scrub the boundaries and download the MP4 and masks. If a key is configured, explicitly choose LaMa for offline work.

**Development.** The built frontend is served by FastAPI. Rebuild with `cd frontend && npm run build`. For hot reload, run `./start.sh` in the project root and `npm run dev` from frontend in another terminal. Vite proxies HTTP and WebSockets to port 8000. The Mac launcher uses 8001 and sets SAM_DEVICE=cpu. Stop the relevant backend with Ctrl+C before restarting after Python or environment changes. Opening the launcher again can reuse the running server.

## 2. Model inventory and deployment status

| Model or component | Execution and responsibility | Status |
|---|---|---|
| Meta SAM 2.1 Hiera Tiny | PyTorch CPU on the M4. Converts clicks or painted keyframes into per-object masks and propagates them through time. | Tested locally. Optional CUDA hole filling is unavailable here. |
| LaMa FP32 | ONNX Runtime CPU, 512 × 512 RGB crop and binary mask. Generates a background still for pixels hidden throughout the shot. | Installed and tested. Offline default without a Google key. |
| Gemini 3.1 Flash Lite Image | Google API, gemini-3.1-flash-lite-image. Edits one cropped reference image using a binary selection mask. | First choice in the Mac editor when a key exists. Live request returned HTTP 429. LaMa fallback passed. Successful cloud image quality remains unverified. |
| Gemini 3.1 Flash Lite | Google API, gemini-3.1-flash-lite. Optional scene description, edge classification and surface classification. | Synthetic request succeeded. Edge guidance is off by default. |
| Netflix VOID Pass 1 | NVIDIA CUDA, CogVideoX-Fun base plus VOID transformer. Processes video, quadmask and background prompt. | Adapter implemented. GPU inference remains unverified. |
| Gemini and Meta SAM 3 for VOID | Separate upstream reasoning and affected-region segmentation stages. | Optional API path. Requires separate setup and model access. Untested end to end. |
| OpenCV, NumPy and FFmpeg | Optical flow, robust motion fitting, sampling, blending, decoding and encoding. | Active processing algorithms and libraries. No learned weights of their own in this workflow. |

**No Hugging Face inference endpoint is connected.** Hugging Face hosts downloadable weights used by setup. SAM 2.1 Large, RAFT, CoTracker3, Depth Anything, Wan VACE, FLUX Fill, Qwen Image Edit and VOID Pass 2 were discussed as future options. None participates in current renders.

## 3. Processing pipeline on Mac

```text
React viewer → FastAPI upload → FFprobe + FFmpeg → frames and preview
                           ↓
Canvas prompts → SAM 2.1 → keyframes → forward and reverse tracking
                           ↓
Combined selection → optional Gemini edge advice → mask expansion
                           ↓
Uploaded plate OR visible-frame recovery → fill persistent gaps if any
                           ↓
Gemini Image → LaMa on failure  |  LaMa directly  |  local patch matching
                           ↓
Align and blend → recover crossing motion → composite → FFmpeg MP4
```

### A. Import, select and track

1. **Import.** The browser uploads MP4, MOV, AVI or MKV as multipart field file. The server creates a random 32-character clip ID and retains the source. FFprobe reads the first video stream. FFmpeg extracts JPEG frames at the average rational frame rate and creates an H.264 preview.
2. **Locate the prompt.** React maps pointer position through the displayed canvas bounds to zero-based source-frame pixel coordinates. The UI displays frames starting at 1. Positive and negative point lists belong to one object and frame.
3. **Segment.** The cached SAM video predictor initializes state from the JPEG directory on each request. It replays saved prompts, applies point labels 1 and 0, and thresholds mask logits above zero. The response includes a PNG URL and a bounding box in x, y, width, height order.
4. **Correct.** Brush and Erase edit a binary selection on canvas. The server checks dimensions, thresholds the grayscale PNG above 127 and records a manual keyframe. A point prompt on that same frame replaces the manual keyframe. Brush edits change the mask, never the original footage.
5. **Propagate.** SAM tracks forward from the earliest keyframe, then backward if that keyframe is later than frame zero. Explicit keyframes are preserved. Each object keeps its own track. A new correction requires propagation again if adjacent frames need to change.
6. **Confirm.** The editor requires one mask per frame. An absent object should have an empty mask. The Mac compositor unions all included IDs, including confirmed effect tracks. Visibility is a display setting. Keep objects to preserve, such as passing cars, out of the removal selection.

### B. Reconstruct the background

7. **Choose the source.** An uploaded, aligned clean still must match the source dimensions. Otherwise, the renderer accumulates unmasked observations and divides by the number of visible samples at each pixel. If every pixel becomes visible, the job reports Visible frames only and skips image generation.
8. **Refine edges.** The default expansion radius is 5 pixels or 8 with a supplied still. Optional Gemini edge guidance adjusts it by −2, 0 or +3 pixels. Smooth, textured and structured surfaces select blur sigma values of 1.7, 1.1 and 0.75. The default is 1.0. The scene description is displayed, while the classifications directly control the compositor.
9. **Find persistent gaps.** Pixels with zero valid observations require synthesis. The renderer includes nearby tracked pixels within a 60-pixel neighborhood to cover swaying leaves, then expands by 4 pixels. Up to 13 sampled frames help select a representative surrounding area with low motion and minimal mask overlap.
10. **Generate once.** The compositor crops the region with surrounding context and pads it square. Gemini Image receives the crop and mask if enabled. On a handled generation error, LaMa runs locally. LaMa uses the downloaded FP32 ONNX model. The separate Local fill option searches nearby patches using image similarity, gradients and structural lines. A generated plate is reused across frames.
11. **Register and blend.** ECC estimates small translations using visible pixels. The compositor accepts high-correlation, limited shifts. A multiband pyramid blends detail and low-frequency color separately. Source pixels outside the supported area are retained. This stage handles the plate boundary. Final per-frame feathering is separate.

### C. Preserve moving objects and export

12. **Detect a crossing.** A fixed background alone can paint grass over a passing car. The engine compares the live frame with a reference in a ring around the stabilized mask. It only attempts more expensive recovery when enough pixels change.
13. **Recover the passing object.** Good Features to Track finds visible corners. Pyramidal Lucas–Kanade optical flow follows them up to 16 frames earlier and later. RANSAC estimates a partial affine transform. The algorithm rejects masked samples and weak matches, aligns donor pixels and weights them by support and temporal distance.
14. **Handle weak tracks.** When tracking cannot produce a usable estimate, overlapping blocks search frames at offsets ±2, ±3 and ±5. Window weighting and a change mask limit the blend. Inspect mirrors, wheels, roof edges and shadows. They can still soften or double when the source never shows the detail clearly. This dedicated motion recovery runs in the persistent-gap branch.
15. **Composite.** The renderer combines the recovered plate and the current source using a Gaussian-feathered mask and OpenCV blendLinear. Alpha 1 uses the repair, alpha 0 keeps the source. Intermediate JPEGs are temporary. The original file is retained separately.
16. **Export.** FFmpeg writes H.264 MP4 at the rational processing rate, CRF 15, yuv420p, with the first available audio stream encoded as AAC at 192 kbps. Odd dimensions are padded to even values. Variable-rate footage is normalized. The pipeline does not preserve original timecode, HDR metadata, alpha, every audio track or a lossless master.

## 4. Model files, code ownership and configuration

All Python service names below live under `backend/app/services/`.

| File | Responsibility |
|---|---|
| frontend/src/main.tsx | React 19, TypeScript, Zustand, canvas events, object state, playback, timeline and backend choice |
| frontend/src/api.ts | HTTP, WebSocket job updates and status polling on disconnect |
| backend/app/main.py | FastAPI routes, request validation, file access, worker queue and hardware flags |
| video_processor.py | Ingest, metadata, frame extraction, preview and final encoding |
| sam2_service.py and mask_manager.py | Predictor, prompt replay, bidirectional propagation, PNG validation and union |
| local_cleanup.py | Mac orchestration, temporal recovery, provider selection, fallback and final compositing |
| gemini_local.py and gemini_plate.py | Optional edge analysis and separate image-generation request |
| lama_service.py and plate_compositor.py | ONNX inference, square crops, registration and multiband blending |
| texture.py | Optional classical patch matching and edge continuation |
| motion_fill.py and crossing.py | Representative frame, motion detection, aligned donors and block fallback |
| quadmask_service.py and vlm_service.py | VOID preparation, Gemini reasoning and SAM 3 subprocesses |
| void_service.py | CUDA checks, input windows, official Pass 1 invocation and remux |

**Local files.** setup.sh pins the SAM and VOID source revisions. The SAM configuration is configs/sam2.1/sam2.1_hiera_t.yaml. The checkpoint is models/sam2/checkpoints/sam2.1_hiera_tiny.pt. LaMa uses models/lama/lama_fp32.onnx and the installer checks its SHA-256 on download. The Python requirements are partly unpinned. Record the working environment before deployment.

**Optional environment variables.** Create a private .env in the project root. Leave out the Google key for an offline installation. Use each developer's own credentials. Restart the server after editing.

```dotenv
SAM_DEVICE=cpu
GEMINI_API_KEY=
GEMINI_IMAGE_MODEL=gemini-3.1-flash-lite-image
GEMINI_LOCAL_MODEL=gemini-3.1-flash-lite
```

**Data handling.** With an API key present the editor selects Gemini → LaMa on a new upload. A persistent gap can send one crop, potentially the whole frame, and a mask to Google. Edge guidance separately sends up to four frames and marked copies. Automatic VOID reasoning can send video. Check footage permissions before enabling any of these. A failed cloud call can still transmit footage. No Google credentials are needed for local LaMa.

**Fallback boundary.** Automatic fallback covers handled Gemini Image generation failures. An error in optional edge guidance can stop the job earlier. Disable guidance and use Render from tracked masks. A configured key in /api/system does not establish available quota. Check the result panel for the method actually used.

## 5. API and storage contracts

| Endpoint | Inputs and outputs |
|---|---|
| POST /api/video/upload | Multipart file → video_id, width, height, fps, rate, duration, frames and source |
| GET /api/video/preview/{id} | Browser MP4 |
| POST /api/segmentation/select | video_id, object_id, frame, positive and negative arrays of [x,y] → mask, bbox and frame map |
| POST /api/segmentation/update-mask | Same IDs plus base64 PNG mask → saved manual keyframe |
| POST /api/segmentation/propagate | video_id and object_id → job_id. Result contains frame-indexed mask URLs |
| GET /api/mask/{id}/{object}/{frame} | Binary PNG, white selected and black preserved |
| POST /api/cleanup/local | video_id, objects and optional flags or plate → job_id. Result includes url, method, frames, guidance and fallback |
| POST /api/cleanup/prepare | video_id, objects, effects, background and auto → job_id. Result includes prepared ID |
| POST /api/cleanup/process | video_id and prepared → VOID inference job_id |
| GET /api/cleanup/status/{job} | State, message and result when complete. The result route /api/cleanup/result/{job} returns the same envelope |
| WS /api/ws/{job} | Updates for queued, running, done or failed jobs |
| GET /api/video/export/{id} | Latest MP4. Append ?job=JOB_ID for one render or ?tracks=1,2 for a ZIP of object PNGs |

**Example offline render.** Replace the ID and object numbers with an uploaded clip and completed tracks. The editor sends explicit flags. The API defaults to local processing when cloud flags are omitted.

```json
{
  "video_id": "REPLACE_WITH_CLIP_ID",
  "objects": [1],
  "lama": true,
  "gemini_image": false,
  "gemini_guidance": false
}
```

**Storage layout.** IDs are 32 lowercase hexadecimal characters. Mask filenames are unpadded. Decoded frames and VOID quadmasks use eight digits.

```text
storage/<video_id>/
  original.<ext>             uploaded source
  meta.json, preview.mp4     metadata and playback proxy
  frames/00000000.jpg        decoded frame zero
  masks/1/0.png              object 1, frame zero
  masks/1/keys.json          point history or null for painted masks
  <prepared_id>/quad/00000000.png
  <prepared_id>/prompt.json
  <render_job_id>/clean.mp4
  latest                     last completed render ID
```

**Operational limits.** One in-process worker serializes heavy jobs. A shared lock also protects manual edits. The browser holds selection state and the server holds job status in memory. A refresh or restart can lose active state even though files remain. Use one backend process. No authentication, storage quotas or retention policy are implemented. Keep the server bound to loopback. Resetting a selection does not purge its files.

## 6. Separate CUDA and VOID path

This branch requires an NVIDIA host. See README.md for installation commands. The current adapter checks CUDA, approximately 40 GB of total VRAM and expected model files. These checks cannot guarantee successful loading or adequate free memory.

1. Install the CogVideoX-Fun-V1.5-5b-InP base directory and void_pass1.safetensors under models/void. Run the CUDA setup and verify model access separately.
2. Supply confirmed primary objects, separate affected tracks and a description of the scene after removal. The GPU editor calls prepare with auto=false. Mac effect tracks are unioned locally, while VOID distinguishes affected regions.
3. For auto=true through the API, configure GEMINI_API_KEY, GEMINI_MODEL and VLM_PYTHON for an environment with SAM 3 and the required packages. The code defaults to gemini-3-pro-preview for this path. Check model availability first. Stage 2 reasons about interactions. Stage 3a produces grey masks. A separate prompt request runs if no description was provided.
4. The official Stage 4 combiner produces the following values. Never pass a binary SAM mask directly as a VOID quadmask.

| Value | Meaning |
|---|---|
| 0 | Primary object only |
| 63 | Primary and affected overlap |
| 127 | Affected region only |
| 255 | Preserve background |

5. Pass the prepared ID to process. The adapter creates windows of up to 197 frames with input_video.mp4, quadmask_0.mp4 and prompt.json containing the bg field. It runs inference/cogvideox_fun/predict_v2v.py with config/quadmask_cogvideox.py. The upstream configuration uses 384 × 672 sampling.
6. The adapter reads generated windows, discards extra padded frames, resizes to source dimensions and encodes the MP4. Check inference.log, frame counts, window seams and audio timing. Pass 2 refinement is outside this implementation.

**Potential Hugging Face extension.** A future GPU worker could run the existing adapter in a private container. Keep tracking and UI on the Mac. Send only authorized shot data, prepared quadmasks and prompts through authenticated storage. Return a durable job ID and result URL. No remote worker, provisioning, billing or HF_TOKEN integration exists today. Validate a short sample on a CUDA host before committing to a hosted endpoint.

## 7. Verification and next engineering tasks

Run from the repository root after setup. The browser test expects Chrome and a running Mac server. It selects LaMa before rendering. Leave TEST_GEMINI_IMAGE unset to avoid requesting cloud generation.

```sh
.venv/bin/python -m pytest backend -q
(cd frontend && npm run build)
(cd frontend && npm test)
```

| Test | What it checks |
|---|---|
| backend/test_flow.py | Real SAM click, propagation from a middle frame, brush masks, four quadmask values, mask ZIP, frame rate and audio |
| backend/test_local.py | Moving and stationary targets, supplied plate, texture and structural line continuity |
| backend/test_plate.py | Multiband boundaries, offline LaMa and HTTP 429 fallback |
| backend/test_gemini.py | Missing key and quota errors. Running the module directly makes a live request |
| backend/test_crossing.py | A moving textured object crossing a stationary mask |
| frontend/smoke.mjs | Upload, selection, confirmation, rendering and mask download in Chrome |

**Manual acceptance shot.** Use a short locked road shot where a leaf crosses a passing car. In the original 240-frame project example, inspect frames around 197–229. Compare the roof, rear window, mirror, bumper, paint line and moving shadow. The last local render preserved the rear window more clearly. The mirror and bumper can still soften. Source footage is deliberately excluded from the handoff package.

**Recommended work order**

1. Reproduce the offline workflow first. Save approved test footage separately and establish repeatable before/after comparisons for occlusion, shadow motion and frame-to-frame flicker.
2. Improve crossing recovery. Inspect alignment confidence, rejected donors and fallback regions. Benchmark the current sparse flow before adding dense flow or a separate vehicle-protection track.
3. Reduce repeated SAM initialization and memory use. Add project reload, durable job state and explicit file cleanup before supporting long or multi-user sessions.
4. Validate the optional cloud paths independently. Test actual Gemini image output with authorized quota and verify VOID on one short and one multi-window clip. Record runtime, memory and quality separately.
5. Before external deployment, add authentication, access controls and retention settings. Review each weight's redistribution and commercial terms, Google data policies and the FFmpeg build.

## 8. Upstream references

- [Meta SAM 2 source and checkpoints](https://github.com/facebookresearch/sam2)
- [LaMa ONNX export used by this project](https://huggingface.co/Carve/LaMa-ONNX)
- [Google Gemini image generation](https://ai.google.dev/gemini-api/docs/image-generation)
- [Netflix VOID source](https://github.com/netflix/void-model) and [Pass 1 weights](https://huggingface.co/netflix/void-model)
- [CogVideoX-Fun base weights](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.5-5b-InP)
- [Meta SAM 3](https://github.com/facebookresearch/sam3)
- [Hugging Face custom container endpoints](https://huggingface.co/docs/inference-endpoints/guides/custom_container)

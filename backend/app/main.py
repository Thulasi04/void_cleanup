import asyncio, base64, json, threading, zipfile, shutil, time
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from uuid import uuid4
from dotenv import load_dotenv
import cv2, numpy as np
from fastapi import FastAPI, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, PositiveInt
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[2] / ".env", interpolate=False)
from .services import (
    pipeline_selector, wan_service,
    quadmask_service,
    video_processor as video,
    mask_manager as masks,
    sam2_service as sam,
)


app = FastAPI()
pool = ThreadPoolExecutor(1)
lock = threading.Lock()
jobs = {}
confirmations = {}
cancellations = {}


class Request(BaseModel):
    video_id: str
    frame: int = Field(0, ge=0)
    object_id: PositiveInt = 1
    positive: list[tuple[int, int]] = []
    negative: list[tuple[int, int]] = []
    mask: str = ""
    objects: list[PositiveInt] = []
    pipeline: Literal["auto", "lama", "vace", "vace_local", "diffueraser", "propainter", "void"] = "auto"
    temporal: bool = True
    width: int = Field(640, ge=64, le=1920)
    height: int = Field(360, ge=64, le=1920)
    confirmation: str = ""
    test_only: bool = False
    prompt: str = Field(wan_service.PROMPT, max_length=3000)
    effects: list[PositiveInt] = []


def valid(s):
    if len(s) != 32 or set(s) - set("0123456789abcdef"):
        raise ValueError("Invalid ID")
    return s


def directory(s):
    d = video.STORE / valid(s)
    if not (d / "meta.json").exists():
        raise HTTPException(404, "Unknown clip")
    return d


def context(r):
    d = directory(r.video_id)
    m = json.loads((d / "meta.json").read_text())
    if r.frame >= m["frames"] or any(
        not (0 <= x < m["width"] and 0 <= y < m["height"])
        for x, y in r.positive + r.negative
    ):
        raise ValueError("Outside clip")
    return d, m


@app.exception_handler(ValueError)
async def invalid(_, exc):
    return JSONResponse({"detail": str(exc)}, 400)


@app.get("/api/system")
def system():
    return pipeline_selector.status()


@app.post("/api/video/upload")
def upload(file: UploadFile):
    return video.ingest(file)


@app.get("/api/video/preview/{s}")
def preview(s: str):
    return FileResponse(directory(s) / "preview.mp4")


@app.get("/api/video/export/{s}")
def export(s: str, job: str = "", tracks: str = ""):
    d = directory(s)
    if tracks:
        target = d / (uuid4().hex + ".zip")
        with zipfile.ZipFile(target, "w") as z:
            for obj in map(int, tracks.split(",")):
                for path in (d / "masks" / str(obj)).glob("*.png"):
                    z.write(path, path.relative_to(d))
        return FileResponse(target, filename="masks.zip")
    if not job and (d / "latest").exists():
        job = (d / "latest").read_text()
    if not job or not (d / valid(job) / "clean.mp4").exists():
        raise HTTPException(404, "No result")
    return FileResponse(
        d / job / "clean.mp4", filename="clean.mp4", content_disposition_type="inline"
    )


@app.get("/api/mask/{s}/{obj}/{i}")
def get_mask(s: str, obj: int, i: int):
    path = directory(s) / "masks" / str(obj) / f"{i}.png"
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, headers={"Cache-Control": "no-store"})


def track(d, r):
    folder = d / "masks" / str(r.object_id)
    return dict(
        object_id=r.object_id,
        masks={
            int(p.stem): f"/api/mask/{d.name}/{r.object_id}/{p.stem}"
            for p in folder.glob("*.png")
        },
    )


@app.post("/api/segmentation/select")
@app.post("/api/segmentation/update-mask")
def edit(r: Request):
    d, m = context(r)
    folder = d / "masks" / str(r.object_id)
    path = folder / f"{r.frame}.png"
    with lock:
        if r.mask:
            a = cv2.imdecode(
                np.frombuffer(base64.b64decode(r.mask.split(",")[-1]), np.uint8), 0
            )
            if a is None or a.shape != (m["height"], m["width"]):
                raise ValueError("Mask size mismatch")
            masks.save(path, a > 127)
            keys = folder / "keys.json"
            data = json.loads(keys.read_text()) if keys.exists() else {}
            data[str(r.frame)] = None
            keys.write_text(json.dumps(data))
        else:
            try:
                sam.run(d, m, r)
            except Exception as exc:
                raise ValueError(f"SAM 2.1 failed. {exc}") from exc
        return dict(
            **track(d, r),
            mask=f"/api/mask/{d.name}/{r.object_id}/{r.frame}",
            bbox=cv2.boundingRect(cv2.imread(str(path), 0)),
        )


def queue(r, fn):
    d, m = context(r) if r is not None else (None, None)
    job = uuid4().hex
    cancelled = threading.Event()
    if r is None or r.pipeline == "vace_local":
        cancellations[job] = cancelled
    jobs[job] = dict(state="queued", message="Queued")

    def progress(message):
        if cancelled.is_set():
            raise InterruptedError("VACE job cancelled")
        if message in ("Video reconstruction complete", "Saving test preview"):
            cancellations.pop(job, None)
        jobs[job] = dict(state="running", message=message)

    def worker():
        try:
            with lock:
                progress("Starting")
                started = time.monotonic()
                result = fn(d, m, r, progress, job)
                if "metrics" in result:
                    result["metrics"]["processing"] = time.monotonic() - started
            jobs[job] = dict(state="done", message="Complete", result=result)
        except Exception as exc:
            jobs[job] = dict(state="cancelled" if cancelled.is_set() else "failed", message=str(exc))
        finally:
            cancellations.pop(job, None)

    pool.submit(worker)
    return dict(job_id=job)


@app.post("/api/segmentation/propagate")
def propagate(r: Request):
    def run(d, m, r, progress, job):
        sam.run(d, m, r, progress)
        return track(d, r)

    return queue(r, run)


class QuadmaskRequest(Request):
    effects: list[PositiveInt] = []
    auto: bool = False
    background: str = "Mask export only"


@app.post("/api/quadmask/generate")
def generate_quadmask(r: QuadmaskRequest):
    ids = r.objects + r.effects
    if not r.objects or len(set(ids)) != len(ids):
        raise ValueError("Select a primary object and use separate tracks for effects")

    def generate(d, m, r, progress, job):
        if r.auto:
            quadmask_service.vlm.check_setup()
        tracks = []
        for obj in ids:
            selection = r.model_copy(update={"object_id": obj})
            folder = d / "masks" / str(obj)
            if not (folder / "keys.json").exists():
                raise ValueError(f"Select or paint object {obj} first")
            sam.run(d, m, selection, progress)
            tracks.append(track(d, selection))
        result = quadmask_service.export(d, m, r, progress, job)
        return dict(**result, tracks=tracks, url=f"/api/quadmask/{d.name}/{job}")

    return queue(r, generate)


@app.get("/api/quadmask/{s}/{job}")
def download_quadmask(s: str, job: str):
    path = directory(s) / valid(job) / "quadmask_0.mp4"
    if not path.is_file():
        raise HTTPException(404, "Quadmask unavailable")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.post("/api/diffueraser/import")
def import_pair(video_file: UploadFile, mask_file: UploadFile):
    """Stage an external white-on-black mask. Confirmation remains mandatory."""
    m = video.ingest(video_file)
    d = directory(m["video_id"])
    path = d / "uploaded-mask.mp4"
    try:
        with path.open("wb") as output:
            shutil.copyfileobj(mask_file.file, output)
        wan_service.validate_video(path,m["width"],m["height"],m["rate"],m["frames"])
        cap = cv2.VideoCapture(str(path))
        try:
            if abs(cap.get(cv2.CAP_PROP_FPS) - float(Fraction(m["rate"]))) > 0.0001:
                raise ValueError("Mask FPS must match the video")
            found = False
            for i in range(m["frames"]):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (m["height"], m["width"]):
                    raise ValueError("Mask dimensions and frame count must match the video")
                mask = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) > 127
                found |= bool(mask.any())
                masks.save(d / "masks/1" / f"{i}.png", mask)
            if cap.read()[0] or not found:
                raise ValueError("Mask is empty or longer than the video")
        finally:
            cap.release()
        return dict(**m, objects=[1], mask_url=f"/api/mask/{d.name}/1/0")
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise


def mask_version(d, m, objects):
    if not objects or len(objects) != len(set(objects)):
        raise ValueError("Choose at least one distinct tracked object")
    version = []
    for obj in objects:
        for i in range(m["frames"]):
            path = d / "masks" / str(obj) / f"{i}.png"
            if not path.is_file():
                raise ValueError("Track the mask across the whole video before confirming.")
            version.append(path.stat().st_mtime_ns)
    return tuple(objects), version


@app.post("/api/mask/confirm")
@app.post("/api/diffueraser/confirm")
def confirm_mask(r: Request):
    d, m = context(r)
    with lock:
        version = mask_version(d, m, r.objects)
        for obj in r.objects:
            if not any(masks.combined(d, [obj], i, m).any() for i in range(m["frames"])):
                raise ValueError(f"Object {obj} has an empty mask")
        token = uuid4().hex
        confirmations[r.video_id] = dict(token=token, version=version, baseline=False)
        return dict(confirmation=token, frames=m["frames"])


def confirmed_render(d, m, r, progress, job):
    state = confirmations.get(r.video_id)
    if (not state or state["token"] != r.confirmation
            or state["version"] != mask_version(d, m, r.objects)):
        raise ValueError("Review the tracked mask and click Confirm Mask again.")
    if r.pipeline == "vace_local":
        if not ({"width","height"} & r.model_fields_set):
            r = r.model_copy(update=dict(width=832,height=480))
        if (r.width, r.height) not in wan_service.SIZES:
            raise ValueError("Choose 832 × 480 or 480 × 832 for VACE.")
        if not r.prompt.strip():
            raise ValueError("Enter a VACE prompt.")
    if r.pipeline == "void":
        if not r.prompt.strip() or not set(r.effects) < set(r.objects):
            raise ValueError("Describe the background and confirm a primary track.")
        r = r.model_copy(update=dict(objects=[i for i in r.objects if i not in r.effects]))
    if max(r.width, r.height) < 256:
        raise ValueError("The longer side must be at least 256 pixels.")
    if r.pipeline == "diffueraser" and (r.width, r.height) == (960, 540) and not state["baseline"]:
        raise ValueError("Pass Test Resolution at 640 × 360 first.")
    result = pipeline_selector.render(d, m, r, progress, job)
    if r.pipeline == "diffueraser" and r.test_only and (r.width, r.height) == (640, 360):
        state["baseline"] = True
    return result


@app.post("/api/vace/download")
def download_wan():
    if not wan_service.installed():
        raise ValueError("Run ./setup-vace.sh on the NVIDIA machine first.")
    return queue(None, wan_service.download)


@app.post("/api/jobs/{job}/cancel")
def cancel(job: str):
    event = cancellations.get(job)
    if event is None:
        raise ValueError("This job cannot be cancelled at its current stage.")
    event.set()
    if jobs[job]["state"]=="queued":
        jobs[job]=dict(state="cancelled",message="VACE job cancelled")
    return dict(job_id=job)


@app.post("/api/vace/test")
def test_wan(r: Request):
    return queue(r.model_copy(update=dict(pipeline="vace_local",test_only=True)), confirmed_render)


@app.post("/api/diffueraser/test")
def test_resolution(r: Request):
    return queue(r.model_copy(update=dict(pipeline="diffueraser", test_only=True)), confirmed_render)


@app.get("/api/video/sample/{s}/{job}")
@app.get("/api/diffueraser/sample/{s}/{job}")
def sample(s: str, job: str):
    path = directory(s) / valid(job) / "test.mp4"
    if not path.is_file():
        raise HTTPException(404, "Unknown test")
    return FileResponse(path, media_type="video/mp4")


@app.post("/api/diffueraser/process")
def diffueraser_process(r: Request):
    return queue(r.model_copy(update=dict(pipeline="diffueraser", test_only=False)), confirmed_render)


@app.post("/api/cleanup/local")
@app.post("/api/cleanup/process")
def process(r: Request):
    if r.pipeline == "diffueraser":
        return diffueraser_process(r)
    if r.pipeline in ("vace_local","propainter","void"):
        return queue(r.model_copy(update=dict(test_only=False)), confirmed_render)
    return queue(r, pipeline_selector.render)


@app.get("/api/cleanup/status/{job}")
@app.get("/api/cleanup/result/{job}")
def status(job: str):
    if job not in jobs:
        raise HTTPException(404, "Unknown job")
    return jobs[job]


@app.websocket("/api/ws/{job}")
async def updates(ws: WebSocket, job: str):
    await ws.accept()
    try:
        while True:
            state = jobs.get(job, dict(state="failed", message="Unknown job"))
            await ws.send_json(state)
            if state["state"] in ("failed", "done", "cancelled"):
                return
            await asyncio.sleep(0.4)
    except WebSocketDisconnect:
        return


dist = video.ROOT / "frontend/dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True))

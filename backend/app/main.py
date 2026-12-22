import asyncio, base64, json, os, threading, zipfile
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
import cv2, numpy as np
from fastapi import FastAPI, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, PositiveInt
from .services import (
    video_processor as video,
    mask_manager as masks,
    sam2_service as sam,
    quadmask_service as quad,
    void_service as engine,
)

app = FastAPI()
pool = ThreadPoolExecutor(1)
lock = threading.Lock()
jobs = {}


class Request(BaseModel):
    video_id: str
    frame: int = Field(0, ge=0)
    object_id: PositiveInt = 1
    positive: list[tuple[int, int]] = []
    negative: list[tuple[int, int]] = []
    mask: str = ""
    objects: list[PositiveInt] = []
    effects: list[PositiveInt] = []
    auto: bool = False
    background: str = ""
    prepared: str = ""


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
    return dict(
        **engine.hardware(),
        gemini=bool(os.getenv("GEMINI_API_KEY")),
        sam=sam.CHECKPOINT.exists(),
    )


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
    d, m = context(r)
    job = uuid4().hex
    jobs[job] = dict(state="queued", message="Queued")

    def progress(message):
        jobs[job] = dict(state="running", message=message)

    def worker():
        try:
            with lock:
                progress("Starting")
                result = fn(d, m, r, progress, job)
            jobs[job] = dict(state="done", message="Complete", result=result)
        except Exception as exc:
            jobs[job] = dict(state="failed", message=str(exc))

    pool.submit(worker)
    return dict(job_id=job)


@app.post("/api/segmentation/propagate")
def propagate(r: Request):
    def run(d, m, r, progress, job):
        sam.run(d, m, r, progress)
        return track(d, r)

    return queue(r, run)


@app.post("/api/cleanup/prepare")
def prepare(r: Request):
    return queue(r, quad.prepare)


@app.post("/api/cleanup/process")
def process(r: Request):
    valid(r.prepared)
    return queue(r, engine.infer)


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
            if state["state"] in ("failed", "done"):
                return
            await asyncio.sleep(0.4)
    except WebSocketDisconnect:
        return


dist = video.ROOT / "frontend/dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True))

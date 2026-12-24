import time, zipfile, io
from fastapi.testclient import TestClient
from .app.main import app, video
import cv2, numpy as np


def test_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "STORE", tmp_path / "store")
    c = TestClient(app)

    def post(url, **kw):
        response = c.post("/api/" + url, json={**data, **kw})
        assert response.is_success, response.text
        result = response.json()
        if "job_id" in result:
            with c.websocket_connect("/api/ws/" + result["job_id"]) as ws:
                while True:
                    j = ws.receive_json()
                    assert j["state"] != "failed", j
                    if j["state"] == "done":
                        return j["result"]
        return result

    path = tmp_path / "test.mp4"
    video.ff(
        "-f",
        "lavfi",
        "-i",
        "color=white:s=160x96:r=24:d=0.21",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=0.21",
        "-vf",
        "drawbox=x=40:y=24:w=60:h=48:color=red:t=fill",
        path,
    )
    meta = c.post(
        "/api/video/upload", files={"file": ("test.mp4", path.read_bytes())}
    ).json()
    s = meta["video_id"]
    d = video.STORE / s
    data = dict(video_id=s, frame=2)
    out = post("segmentation/select", positive=[[65, 40]], negative=[[4, 5]])
    assert out["bbox"][2] > 20
    result = post("segmentation/propagate")
    assert len(result["masks"]) == meta["frames"]
    import base64

    mask = np.zeros((96, 160), np.uint8)
    mask[45:90, 55:130] = 255
    for i in range(meta["frames"]):
        post(
            "segmentation/update-mask",
            frame=i,
            object_id=2,
            mask=base64.b64encode(cv2.imencode(".png", mask)[1]).decode(),
        )
    from .app.services import sam2_service, lama_service

    assert sam2_service.predictor.cache_info().currsize == 0
    render = post("cleanup/process", objects=[1, 2], pipeline="lama", temporal=True)
    assert render["pipeline"] == "lama"
    assert lama_service.session.cache_info().currsize == 0
    assert c.get(render["url"]).headers["content-type"] == "video/mp4"
    assert np.array_equal(cv2.imread(str(d / "masks/2/2.png"), 0), mask)
    cap = cv2.VideoCapture(str(d / (d / "latest").read_text() / "clean.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == meta["frames"]
    assert cap.get(cv2.CAP_PROP_FPS) == 24
    cap.release()
    assert (
        len(
            zipfile.ZipFile(
                io.BytesIO(c.get("/api/video/export/" + s + "?tracks=1").content)
            ).namelist()
        )
        == meta["frames"]
    )


def test_export_timing_and_audio(tmp_path):
    import json
    import subprocess

    source = tmp_path / "audio.mov"
    target = tmp_path / "export.mp4"
    video.ff("-f", "lavfi", "-i", "sine=duration=1.001", source)
    for i in range(24):
        assert cv2.imwrite(
            str(tmp_path / f"{i:08}.jpg"), np.full((96, 160, 3), i * 10, np.uint8)
        )
    video.encode(tmp_path, target, "24000/1001", source)
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", target]
        )
    )
    v, a = info["streams"]
    assert (v["width"], v["height"], v["avg_frame_rate"], v["nb_frames"]) == (
        160,
        96,
        "24000/1001",
        "24",
    )
    assert a["codec_type"] == "audio"
    assert abs(float(a["duration"]) - float(v["duration"])) < 1 / 24

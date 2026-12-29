import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from .app.main import app, video


def test_quadmask_download(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "STORE", tmp_path / "store")
    client = TestClient(app)
    path = tmp_path / "clip.mp4"
    video.ff("-f", "lavfi", "-i", "color=white:s=160x96:r=24:d=0.2",
             "-vf", "drawbox=x=40:y=24:w=60:h=48:color=red:t=fill", path)
    meta = client.post("/api/video/upload", files={"file": ("clip.mp4", path.read_bytes())}).json()
    data = dict(video_id=meta["video_id"], frame=2)
    endpoint = "/api/quadmask/generate"
    assert client.post(endpoint, json=data).status_code == 400
    for obj, x in [(1, 40), (2, 70)]:
        mask = np.zeros((96, 160), np.uint8)
        mask[24:72, x:x+60] = 255
        encoded = base64.b64encode(cv2.imencode(".png", mask)[1]).decode()
        assert client.post("/api/segmentation/update-mask",
                           json=dict(**data, object_id=obj, mask=encoded)).is_success
    job = client.post(endpoint, json=dict(**data, objects=[1], effects=[2])).json()
    with client.websocket_connect("/api/ws/" + job["job_id"]) as ws:
        while True:
            status = ws.receive_json()
            assert status["state"] != "failed", status
            if status["state"] == "done":
                break
    response = client.get(status["result"]["url"])
    assert "attachment" in response.headers["content-disposition"]
    output = tmp_path / "download.mp4"
    output.write_bytes(response.content)
    cap = cv2.VideoCapture(str(output))
    assert cap.get(cv2.CAP_PROP_FPS) == 24
    for i in range(meta["frames"]):
        ok, frame = cap.read()
        assert ok and frame.shape == (96, 160, 3)
        assert set(np.unique(frame)) <= {0, 63, 127, 255}
        if i == 0:
            assert 127 not in frame
        if i == 2:
            assert frame[40, [50, 80, 110, 140], 0].tolist() == [0, 63, 127, 255]
    assert not cap.read()[0]
    cap.release()

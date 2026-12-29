from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from .app.services import diffueraser_service as de, pipeline_selector as selector
from .app.services.video_processor import ff


def test_diffueraser(tmp_path, monkeypatch):
    d = tmp_path
    (d / "frames").mkdir()
    (d / "masks/1").mkdir(parents=True)
    for i in range(24):
        cv2.imwrite(str(d / f"frames/{i:08}.jpg"), np.full((180, 320, 3), 230, np.uint8))
        mask = np.zeros((180, 320), bool)
        mask[40:120, 40+i*8:70+i*8] = True
        de.mask_manager.save(d / f"masks/1/{i}.png", mask)
    ff("-framerate", "30000/1001", "-i", d / "frames/%08d.jpg", d / "source.mp4")
    m = dict(frames=24, width=320, height=180, source="source.mp4", rate="30000/1001")
    r = SimpleNamespace(objects=[1], pipeline="diffueraser", width=320, height=180, test_only=False, frame=0)
    monkeypatch.setattr(selector.sam, "unload_model", lambda: None)
    monkeypatch.setattr(selector.gpu, "inspect", lambda: {"compatible": False})
    monkeypatch.setattr(de, "HOST", "")
    with pytest.raises(ValueError, match="office machine"):
        selector.render(d, m, r, print, "blocked")

    def simulate(folder, count):
        assert count == 24
        for name in de.worker.FILES[:2]:
            cap = cv2.VideoCapture(str(folder / name))
            assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(30000/1001)
            for i in range(count):
                ok, image = cap.read()
                assert ok and image.shape == (184, 320, 3)
                if name == "mask.mp4":
                    assert image[80, 55+i*8, 0] == 255 and image[0, 0, 0] == 0
            assert not cap.read()[0]
            cap.release()
        (folder / "metrics.json").write_text("{}")
        return folder / "mask.mp4"

    monkeypatch.setattr(de, "HOST", "gpu")
    monkeypatch.setattr(de, "remote", simulate)
    result = selector.render(d, m, r, print, "success")
    assert result["pipeline"] == "diffueraser" and result["frames"] == 24
    assert (d / "success/clean.mp4").exists()
    monkeypatch.setattr(de, "remote", lambda folder, count: folder / "missing.mp4")
    with pytest.raises(ValueError, match="incomplete"):
        selector.render(d, m, r, print, "failed")
    assert (d / "latest").read_text() == "success"


def test_confirmed_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from .app import main

    monkeypatch.setattr(main.video, "STORE", tmp_path / "store")
    monkeypatch.setattr(de, "HOST", "")
    monkeypatch.setattr(selector.sam, "unload_model", lambda: None)
    monkeypatch.setattr(selector.gpu, "inspect", lambda: {"compatible": False})
    client = TestClient(main.app)
    clip = tmp_path / "v.mp4"
    ff("-f", "lavfi", "-i", "color=white:s=320x180:r=24:d=1", clip)
    files = {k: ("v.mp4", clip.read_bytes()) for k in ("video_file", "mask_file")}
    base = "/api/diffueraser/"
    uploaded = client.post(base + "import", files=files)
    assert uploaded.is_success, uploaded.text
    data = dict(video_id=uploaded.json()["video_id"], objects=[1])

    def failure(endpoint, **changes):
        job = client.post(endpoint, json={**data, **changes}).json()["job_id"]
        with client.websocket_connect("/api/ws/" + job) as ws:
            while True:
                status = ws.receive_json()
                assert status["state"] != "done"
                if status["state"] == "failed":
                    return status["message"]

    assert "Confirm Mask" in failure("/api/cleanup/process", pipeline="diffueraser")
    assert client.post(base + "test", json=dict(**data, width=-1)).status_code == 422
    data["confirmation"] = client.post(base + "confirm", json=data).json()["confirmation"]
    assert "640" in failure(base + "test", width=960, height=540)
    assert failure(base + "test") == "GPU testing requires the NVIDIA office machine."
    d = main.directory(data["video_id"])
    de.mask_manager.save(d / "masks/1/0.png", np.zeros((180, 320), bool))
    assert "Confirm Mask" in failure(base + "process")
    assert not (d / "latest").exists()


def test_prior_timing(tmp_path):
    prior, target = tmp_path / "prior.mp4", tmp_path / "aligned.mp4"
    ff("-f", "lavfi", "-i", "color=s=320x184:r=2997/100:d=0.8", "-c:v", "mpeg4", prior)
    de.worker.align_prior(prior, target, "30000/1001")
    cap = cv2.VideoCapture(str(target))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 24
    assert cap.get(cv2.CAP_PROP_FPS) == 30000/1001
    cap.release()
    de.worker.validate_prior(target, 24, "30000/1001")
    with pytest.raises(ValueError, match="ProPainter prior"):
        de.worker.validate_prior(target, 25, "30000/1001")
    with pytest.raises(ValueError, match="ProPainter prior"):
        de.worker.validate_prior(target, 24, "30")


def test_blend_repair():
    mask = np.zeros((24, 32), np.uint8)
    mask[8:16, 8:24] = 1
    source = np.zeros((24, 32, 3), np.uint8)
    cleaned = de.blend_repair(source, np.full_like(source, 255), mask)
    assert np.all(cleaned[mask == 1] == 255)
    assert 0 < cleaned[12, 6, 0] < cleaned[12, 7, 0] < 255
    assert np.array_equal(cleaned[:, :5], source[:, :5])

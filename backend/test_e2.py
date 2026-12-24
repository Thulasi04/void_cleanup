"""Non-commercial CPU inference smoke test using installed HQ weights."""

from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from .app.services import e2_service, pipeline_selector, mask_manager, video_processor


def test_missing_e2(monkeypatch, tmp_path):
    monkeypatch.setattr(e2_service, "WEIGHTS", tmp_path / "missing")
    assert "missing" in e2_service.E2HQ.check_compatibility({})


def test_e2_export(tmp_path):
    if e2_service.E2HQ.check_compatibility({}):
        pytest.skip("Run ./setup-e2fgvi.sh for the optional HQ model")
    m = dict(width=320, height=180, frames=7, source="original.mp4", rate="24")
    (tmp_path / "frames").mkdir()
    for i in range(m["frames"]):
        image = np.full((180, 320, 3), 150, np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[50:80, 110 + i : 140 + i] = 1
        image[mask > 0] = (0, 0, 255)
        mask_manager.save(tmp_path / f"masks/1/{i}.png", mask)
        assert cv2.imwrite(str(tmp_path / f"frames/{i:08}.jpg"), image)
    video_processor.ff(
        "-framerate", "24", "-i", tmp_path / "frames/%08d.jpg", tmp_path / m["source"]
    )
    request = SimpleNamespace(objects=[1], pipeline="e2hq", temporal=True)
    result = pipeline_selector.render(tmp_path, m, request, print, "hq")
    assert result["pipeline"] == "e2hq", result
    cap = cv2.VideoCapture(str(tmp_path / "hq/clean.mp4"))
    for i in range(m["frames"]):
        ok, img = cap.read()
        assert ok and img.shape == image.shape
        assert img[55:75, 117:135, 2].mean() < 225
        assert np.abs(img[5:20, 5:20].astype(float) - 150).mean() < 8
    cap.release()

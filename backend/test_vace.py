from types import SimpleNamespace
import cv2
import httpx
import numpy as np
import pytest
from .app.services import vace_service as v, pipeline_selector as sel


def test_cloud(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_ENDPOINT_URL", "https://example.com")
    assert v.VACE.check_compatibility({})
    monkeypatch.setenv(
        "HF_ENDPOINT_URL", "https://test.us-east-1.aws.endpoints.huggingface.cloud"
    )
    a = v.VACE(print)
    a.load_model()
    assert a.client.headers["authorization"] == "Bearer hf_test"
    mask = np.zeros((80, 80), np.uint8)
    mask[20:60, 20:60] = 1
    monkeypatch.setattr(
        v, "read_frame", lambda *args: (np.zeros((80, 80, 3), np.uint8), mask)
    )

    def handle(url, json):
        assert len(json["frames"]) == len(json["masks"]) <= 17
        return httpx.Response(200, json={"frames": json["masks"]})

    monkeypatch.setattr(a.client, "post", handle)
    a.process_video(
        None,
        dict(width=80, height=80, frames=18),
        SimpleNamespace(objects=[1]),
        tmp_path,
    )
    assert len(list(tmp_path.glob("*.jpg"))) == 18
    image = cv2.imread(str(tmp_path / "00000013.jpg"))
    assert image[40, 40].min() > 245 and image[0, 0].max() < 10
    monkeypatch.setattr(
        a.client, "post", lambda *args, **kwargs: httpx.Response(401, text="hf_test")
    )
    with pytest.raises(v.VACE.Error, match="^VACE endpoint HTTP 401$"):
        a.infer([], [])
    a.unload_model()


def test_missing_token(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(sel.gpu, "inspect", lambda: {})
    monkeypatch.setattr(sel.sam, "unload_model", lambda: None)
    monkeypatch.setattr(sel.LaMa, "check_compatibility", staticmethod(lambda hw: ""))
    for name in ("load_model", "process_video", "unload_model"):
        monkeypatch.setattr(sel.LaMa, name, lambda *args: None)
    monkeypatch.setattr(sel.export_service, "export", lambda *args: {})
    result = sel.render(
        tmp_path,
        {},
        SimpleNamespace(objects=[1], pipeline="vace", temporal=True),
        print,
        "test",
    )
    assert result["pipeline"] == "lama" and "HF_TOKEN" in result["fallback"]


def test_local_no_cuda_never_uploads(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv(
        "HF_ENDPOINT_URL", "https://example.aws.endpoints.huggingface.cloud"
    )
    monkeypatch.setattr(sel.gpu, "inspect", lambda: {"compatible": False})
    monkeypatch.setattr(sel.sam, "unload_model", lambda: None)
    monkeypatch.setattr(sel.LaMa, "check_compatibility", staticmethod(lambda hw: ""))
    monkeypatch.setattr(v.VACE, "infer", lambda *args: pytest.fail("unexpected upload"))
    for name in ("load_model", "process_video", "unload_model"):
        monkeypatch.setattr(sel.LaMa, name, lambda *args: None)
    monkeypatch.setattr(sel.export_service, "export", lambda *args: {})
    result = sel.render(
        tmp_path,
        {},
        SimpleNamespace(objects=[1], pipeline="vace_local", temporal=True),
        print,
        "test",
    )
    assert result["pipeline"] == "lama" and "CUDA" in result["fallback"]


def test_local_window_padding():
    from deploy.vace.wan_inference import reconstruct

    frame = v.encode(np.zeros((480, 832, 3), np.uint8), ".png")

    def fake(**kw):
        assert len(kw["mask"]) == len(kw["video"]) == kw["num_frames"] == 9
        return SimpleNamespace(frames=[kw["video"]])

    assert len(reconstruct(fake, [frame] * 6, [frame] * 6)) == 6

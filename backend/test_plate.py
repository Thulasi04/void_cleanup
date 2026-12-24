import cv2
import numpy as np
import pytest
from .test_gemini import sample
from .app.services import local_cleanup, video_processor, lama_service, plate_compositor


def test_external_edits_are_clipped():
    base = np.full((128,128,3),128,np.uint8)
    mask = np.zeros((128,128),np.uint8)
    mask[45:75,45:75]=1
    out = plate_compositor.multiband(base,np.zeros_like(base),mask)
    assert np.array_equal(out[:38],base[:38])
    assert out[60,60,0]<100


@pytest.mark.skipif(not lama_service.WEIGHTS.exists(),reason="LaMa weights not installed")
def test_lama_default_offline(tmp_path, monkeypatch):
    from types import SimpleNamespace as Request
    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("Unexpected cloud request"))
    d,m,_ = sample(tmp_path)
    r = Request(video_id="test", plate="", objects=[1])
    video_processor.ff("-f","lavfi","-i","sine=duration=0.04",d/"audio.wav")
    result = local_cleanup.render(d,m,r,print,"test")
    assert "LaMa" in result["method"]
    video = cv2.VideoCapture(str(d/"test/clean.mp4"))
    ok,img = video.read()
    assert ok
    assert np.abs(img[50:70,70:90].astype(float)-200).mean()<30


def test_quota_falls_back_to_lama(tmp_path, monkeypatch):
    import httpx
    d,m,r = sample(tmp_path)
    r.gemini_guidance = False
    r.gemini_image = True
    monkeypatch.setenv("GEMINI_API_KEY","test")
    monkeypatch.delenv("GEMINI_IMAGE_MODEL",raising=False)
    calls = []
    def denied(url, **kwargs):
        calls.append(url)
        return httpx.Response(429)
    monkeypatch.setattr(httpx,"post",denied)
    video_processor.ff("-f","lavfi","-i","sine=duration=0.04",d/"audio.wav")
    result = local_cleanup.render(d,m,r,lambda _:None,"fallback")
    assert len(calls)==1 and "gemini-3.1-flash-lite-image:" in calls[0]
    assert "429" in result["fallback"] and "LaMa" in result["method"]
    assert (d/"fallback/clean.mp4").is_file()

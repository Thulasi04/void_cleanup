import cv2
import numpy as np
import httpx
import pytest
from types import SimpleNamespace as Request
from .app.services import local_cleanup
from .app.services import video_processor


def sample(d):
    (d/"frames").mkdir()
    (d/"masks/1").mkdir(parents=True)
    img = np.full((120,160,3),200,np.uint8)
    mask = np.zeros((120,160),np.uint8)
    mask[35:85,55:105] = 255
    img[mask>0] = (0,0,255)
    cv2.imwrite(str(d/"frames/00000000.jpg"),img)
    cv2.imwrite(str(d/"masks/1/0.png"),mask)
    return d,dict(width=160,height=120,frames=1,source="audio.wav",rate="24"),Request(video_id="test",frame=0,plate="",objects=[1],gemini_guidance=True)


def test_errors(tmp_path,monkeypatch):
    args = sample(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    with pytest.raises(ValueError,match="GEMINI_API_KEY"):
        local_cleanup.gemini_local.analyze(*args)
    monkeypatch.setenv("GEMINI_API_KEY","test")
    monkeypatch.setattr(httpx,"post",lambda *a,**k:httpx.Response(429))
    with pytest.raises(ValueError,match="429"):
        local_cleanup.gemini_local.analyze(*args)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as folder:
        args = sample(Path(folder))
        video_processor.ff("-f","lavfi","-i","sine=duration=0.04",Path(folder)/"audio.wav")
        print(local_cleanup.render(*args,print,"demo")["guidance"])

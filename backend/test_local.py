import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from .app.services import local_cleanup, mask_manager, video_processor


def test_mac_cleanup(tmp_path):
    d = tmp_path
    (d/"frames").mkdir()
    video_processor.ff("-f","lavfi","-i","sine=duration=0.25",d/"audio.wav")
    m = dict(height=96,width=160,frames=6,source="audio.wav",rate="24")
    r = SimpleNamespace(objects=[1],plate="")
    still = np.full((96,160,3), 180, np.uint8)

    def generate(moving):
        for i in range(6):
            x = 10+i*20 if moving else 10
            image = still.copy()
            mask = np.zeros((96,160),bool)
            mask[30:60,x:x+24] = True
            image[mask] = [0,0,255]
            mask_manager.save(d/f"masks/1/{i}.png",mask)
            assert cv2.imwrite(str(d/f"frames/{i:08}.jpg"),image)

    def render(name):
        local_cleanup.render(d,m,r,lambda message:None,name)
        cap = cv2.VideoCapture(str(d/name/"clean.mp4"))
        for i in range(6):
            ok,img = cap.read()
            assert ok and img.shape == still.shape
            assert np.max(np.abs(img.astype(float)-180)) < 12
        cap.release()

    generate(True)
    render("moving")
    generate(False)
    r.plate = base64.b64encode(cv2.imencode(".png",still)[1]).decode()
    render("stationary")


def test_texture_fill_keeps_grass_and_line():
    from .app.services.texture import restore
    rng = np.random.default_rng(31)
    frame = np.full((180,360,3),165,np.uint8)
    frame[90:]=rng.integers([25,85,40],[70,160,105],size=(90,360,3),dtype=np.uint8)
    frame[83:90]=240
    missing = np.zeros(frame.shape[:2],np.uint8)
    missing[42:139,160:205]=1
    frame[missing>0]=0
    result = restore(frame,missing,lambda _:None)
    assert result[85:89,165:200].mean()>220
    assert result[105:130,165:200,1].std()>10
    assert result[105:130,165:200,1].mean()>90
    assert np.array_equal(result[:30],frame[:30])

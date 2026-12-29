from types import SimpleNamespace
import runpy
import cv2
import numpy as np
import pytest
from .app.services import wan_service as wan


def pair(d):
    (d/"frames").mkdir()
    m = dict(width=160,height=90,frames=6,rate="30000/1001")
    r = SimpleNamespace(width=832,height=480,prompt="restore road",objects=[1],frame=3,test_only=True)
    for i in range(6):
        frame = np.zeros((90,160,3),np.uint8)
        frame[20:50,10+i*15:30+i*15] = 255
        cv2.imwrite(str(d/f"frames/{i:08}.jpg"), frame)
        wan.mask_manager.save(d/f"masks/1/{i}.png",frame[:,:,0]>0)
    return m,r


def test_pair(tmp_path):
    m,r = pair(tmp_path)
    first,count,box = wan.prepare(tmp_path,m,r,tmp_path,print)
    assert (first,count,box)==(0,6,(0,6,832,468))
    path=tmp_path/"0/src_mask.mp4"
    with pytest.raises(ValueError,match="timestamps"):
        wan.validate_video(path,832,480,"24",9)
    with pytest.raises(ValueError,match="frame count"):
        wan.validate_video(path,832,480,m["rate"],8)
    r.width,r.height=1280,720
    with pytest.raises(ValueError,match="supports"):
        wan.prepare(tmp_path,m,r,tmp_path,print)


def test_native_processor(tmp_path):
    pytest.importorskip("decord")
    processor=wan.files.SOURCE/"wan/utils/vace_processor.py"
    if not processor.is_file():
        pytest.skip("Install pinned Wan source for processor test")
    m,r=pair(tmp_path)
    wan.prepare(tmp_path,m,r,tmp_path,print)
    cls=runpy.run_path(str(processor))["VaceVideoProcessor"]
    proc=cls((4,16,16),480*832,480*832,16,16,True,32760,True)
    image,mask,ids,shape,_=proc.load_video_pair(str(tmp_path/"0/src_video.mp4"),str(tmp_path/"0/src_mask.mp4"))
    assert ids==list(range(9)) and shape==(480,832)
    assert image.shape==mask.shape==(3,9,480,832)
    for i in range(9):
        x=round((20+min(i,5)*15)*5.2)
        assert abs(image[0,i,180,x])<.03 and mask[0,i,180,x]>.95 and mask[0,i,0,x]<-.95


def test_inventory(tmp_path, monkeypatch):
    import hashlib
    files = wan.files
    monkeypatch.setattr(files,"DIRECTORY",tmp_path)
    monkeypatch.setattr(files,"MANIFEST",{"files":{"tiny":[4,hashlib.sha256(b"good").hexdigest()]}})
    assert files.missing()==["tiny"]
    (tmp_path/"tiny").write_bytes(b"good")
    files.verify(download=True)
    (tmp_path/"tiny").write_bytes(b"oops")
    with pytest.raises(ValueError, match="damaged"):
        files.verify()


def test_cancel_queued(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from .app import main
    client = TestClient(main.app)
    monkeypatch.setattr(wan,"installed",lambda:True)
    monkeypatch.setattr(wan,"download",lambda *args:pytest.fail("cancelled job ran"))
    with main.lock:
        job = client.post("/api/vace/download").json()["job_id"]
        assert client.post(f"/api/jobs/{job}/cancel").is_success
        assert client.get(f"/api/cleanup/status/{job}").json()["state"]=="cancelled"
    main.pool.submit(lambda:None).result(timeout=10)


def test_reject_missing_outputs(tmp_path,monkeypatch):
    m,r=pair(tmp_path)
    monkeypatch.setattr(wan,"worker",lambda *args:{})
    with pytest.raises(ValueError,match="output missing"):
        wan.LocalVACE(print).process_video(tmp_path,m,r,tmp_path)

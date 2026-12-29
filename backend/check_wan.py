"""Office-only acceptance run through the studio API. Requires real VACE output."""
import argparse
from pathlib import Path
import tempfile
import time

import cv2
import httpx

from .app.services.video_processor import ff


def check(api, work, full):
    hw = api.get("/system").raise_for_status().json()
    if hw["vace_local_warning"]:
        raise RuntimeError(hw["vace_local_warning"])
    print(hw["name"], hw["free"], "GiB free")
    files = {}
    for key, color, side in (("video_file","gray",320), ("mask_file","black",320)):
        path = work / (key+".mp4")
        fill = "red" if key == "video_file" else "white"
        ff("-f","lavfi","-i",f"color={color}:s={side}x180:r=16:d=1.0625",
           "-vf",f"drawbox=x=120:y=50:w=64:h=80:color={fill}:t=fill",
           "-c:v","libx264","-crf",0,path)
        files[key] = (path.name,path.read_bytes(),"video/mp4")
    meta = api.post("/diffueraser/import",files=files).raise_for_status().json()
    data = dict(video_id=meta["video_id"],objects=[1],width=832,height=480,pipeline="vace_local")
    data["confirmation"] = api.post("/mask/confirm",json=data).raise_for_status().json()["confirmation"]
    route = "/cleanup/process" if full else "/vace/test"
    job = api.post(route,json=data).raise_for_status().json()["job_id"]
    print("Job",job)
    previous = ""
    while True:
        state = api.get("/cleanup/status/"+job).raise_for_status().json()
        if state["state"] in ("cancelled","failed"):
            raise RuntimeError(state["message"])
        if state["state"]=="done":
            break
        if previous != state["message"]:
            previous=state["message"]
            print(previous,flush=True)
        time.sleep(2)
    result = state["result"]
    if result["pipeline"]!="vace_local" or result["metrics"]["inference"]<=0:
        raise RuntimeError("Native VACE execution was not verified")
    output = work/"output.mp4"
    output.write_bytes(api.get(result["url"].removeprefix("/api")).raise_for_status().content)
    cap=cv2.VideoCapture(str(output))
    try:
        for _ in range(17):
            ok,frame=cap.read()
            if not ok or frame.shape[:2]!=(180,320):
                raise RuntimeError("Invalid output frame")
        if cap.read()[0] or cap.get(cv2.CAP_PROP_FPS)!=16:
            raise RuntimeError("Invalid output timing")
    finally:
        cap.release()
    print(result["metrics"])
    print("Inspect",str(api.base_url).removesuffix("/api/")+result["url"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, httpx.Client(base_url="http://127.0.0.1:8000/api/",timeout=120,trust_env=False) as client:
        check(client,Path(tmp),args.full)

import json, runpy, shutil
import cv2, numpy as np
from . import mask_manager as masks, vlm_service as vlm
from .video_processor import ff


def prepare(d, m, r, progress, job):
    if not r.objects or set(r.objects) & set(r.effects):
        raise ValueError("Confirm a primary object and separate affected tracks")
    bg = r.background.strip()
    if not bg and not r.auto:
        raise ValueError("Describe the remaining scene for manual processing")
    folder = d / job
    folder.mkdir()
    combine = runpy.run_path(str(vlm.SCRIPTS / "stage4_combine_masks.py"))[
        "combine_masks"
    ]
    first = None
    progress("Checking tracks")
    for i in range(m["frames"]):
        a = masks.combined(d, r.objects, i, m)
        if a.any() and first is None:
            first = i
            shutil.copy(d / f"frames/{i:08}.jpg", folder / "first_frame.jpg")
            (folder / "segmentation_info.json").write_text(
                json.dumps(dict(first_appears_frame=i))
            )
            masks.save(folder / "target.png", ~a)
        if r.auto:
            masks.save(folder / f"black/{i:08}.png", ~a)
    if first is None:
        raise ValueError("Empty primary mask")
    cap = None
    if r.auto:
        ff("-i", d / "preview.mp4", "-an", "-c:v", "copy", folder / "input_video.mp4")
        ff(
            "-framerate",
            m["rate"],
            "-i",
            folder / "black/%08d.png",
            "-crf",
            0,
            folder / "black_mask.mp4",
        )
        bg = vlm.analyze(folder, bg, progress)
        cap = cv2.VideoCapture(str(folder / "grey_mask.mp4"))
    if not bg:
        raise ValueError("No background returned")
    (folder / "quad").mkdir()
    for i in range(m["frames"]):
        a = masks.combined(d, r.objects, i, m)
        b = masks.combined(d, r.effects, i, m)
        if cap:
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != a.shape:
                raise ValueError("Invalid SAM 3 affected track")
            b |= frame[:, :, 0] < 191
        q = combine((~a).astype("uint8") * 255, np.where(b, 127, 255).astype("uint8"))
        if not cv2.imwrite(str(folder / f"quad/{i:08}.png"), q):
            raise ValueError("Cannot store quadmask")
        progress(f"Quadmask {i + 1} / {m['frames']}")
    if cap:
        cap.release()
    (folder / "prompt.json").write_text(json.dumps(dict(bg=bg)))
    return dict(prepared=job, background=bg, automatic=r.auto, frames=m["frames"])

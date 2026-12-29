"""One common export path. Publish only complete jobs."""

import os
import subprocess
import json
import cv2
from .video_processor import encode


def write(folder, i, image):
    if not cv2.imwrite(
        str(folder / f"{i:08}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 98]
    ):
        raise OSError("Frame write failed. Check disk space.")


def export(d, m, job, folder, progress, validate=None):
    progress("Export · encoding MP4 and source audio")
    work = d / job
    work.mkdir(exist_ok=True)
    target = work / "pending.mp4"
    encode(folder, target, m["rate"], d / m["source"])
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate",
                "-of",
                "json",
                target,
            ]
        )
    )["streams"][0]
    from fractions import Fraction

    if (
        int(info["nb_frames"]),
        info["width"],
        info["height"],
        Fraction(info["avg_frame_rate"]),
    ) != (m["frames"], m["width"], m["height"], Fraction(m["rate"])):
        raise ValueError("Export failed source geometry or timing validation")
    if validate:
        validate(target, m["width"], m["height"], m["rate"], m["frames"])
    os.replace(target, work / "clean.mp4")
    (d / "latest").write_text(job)
    return dict(url=f"/api/video/export/{d.name}?job={job}", frames=m["frames"])

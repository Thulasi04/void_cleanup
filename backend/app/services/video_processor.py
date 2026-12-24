import json, subprocess, shutil
from fractions import Fraction
from pathlib import Path
from uuid import uuid4
import cv2

ROOT = Path(__file__).resolve().parents[3]
STORE = ROOT / "storage"
VOID = ROOT / "models/void"


def ff(*args):
    p = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *map(str, args)],
        capture_output=True,
    )
    if p.returncode:
        raise ValueError(p.stderr.decode(errors="replace")[-500:] or "FFmpeg failed")


def ingest(file):
    ext = Path(file.filename).suffix.lower()
    if ext not in (".mp4", ".mov", ".avi", ".mkv"):
        raise ValueError("Choose MP4, MOV, AVI or MKV")
    d = STORE / uuid4().hex
    (d / "frames").mkdir(parents=True)
    source = d / ("original" + ext)
    with source.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        info = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", source]
            )
        )
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        rate = Fraction(v["avg_frame_rate"])
        if rate <= 0 or rate > 500:
            raise ValueError()
        ff(
            "-i",
            source,
            "-map",
            "0:v:0",
            "-vf",
            f"fps={rate}",
            "-q:v",
            1,
            "-start_number",
            0,
            d / "frames/%08d.jpg",
        )
        h, w = cv2.imread(str(d / "frames/00000000.jpg")).shape[:2]
        n = sum(1 for _ in (d / "frames").glob("*.jpg"))
        encode(d / "frames", d / "preview.mp4", str(rate), source)
        meta = dict(
            video_id=d.name,
            width=w,
            height=h,
            fps=float(rate),
            rate=str(rate),
            frames=n,
            duration=n / float(rate),
            source=source.name,
        )
        (d / "meta.json").write_text(json.dumps(meta))
        return meta
    except Exception as exc:
        shutil.rmtree(d)
        raise ValueError(f"Cannot decode video. {exc}") from exc


def encode(frames, target, rate, source):
    sample = cv2.imread(str(frames / "00000000.jpg"))
    if sample is None:
        raise ValueError("Missing export frames")
    odd = any(k % 2 for k in sample.shape[:2])
    ff(
        "-framerate",
        rate,
        "-i",
        frames / "%08d.jpg",
        "-i",
        source,
        "-map",
        "0:v",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-crf",
        15,
        "-pix_fmt",
        "yuv444p" if odd else "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        target,
    )

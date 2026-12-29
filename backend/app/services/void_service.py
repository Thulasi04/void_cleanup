import os, sys, subprocess, shutil
import cv2
from .video_processor import VOID, ff, encode

BASE = VOID / "CogVideoX-Fun-V1.5-5b-InP"
WEIGHTS = VOID / "void_pass1.safetensors"


def hardware():
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return dict(
                cuda=True,
                free=round(free / 2**30, 1),
                total=round(total / 2**30, 1),
                weights=WEIGHTS.is_file()
                and (BASE / "vae").is_dir()
                and (BASE / "text_encoder").is_dir(),
            )
    except (ImportError, RuntimeError, OSError):
        pass
    return dict(cuda=False, free=0, total=0, weights=False)


def infer(d, m, r, progress, job):
    hw = hardware()
    if not hw["cuda"] or hw["total"] < 39:
        raise ValueError("VOID requires a CUDA GPU with 40 GB or more VRAM")
    if not hw["weights"]:
        raise ValueError("Install VOID Pass 1 and CogVideoX-Fun weights")
    prepared = d / r.prepared
    if not (prepared / "prompt.json").exists():
        raise ValueError("Prepare the quadmask first")
    work = d / job
    frames = work / "result"
    frames.mkdir(parents=True)
    seqs = []
    for start in range(0, m["frames"], 197):
        seq = work / "inputs" / f"shot{start}"
        seq.mkdir(parents=True)
        seqs.append(seq.name)
        count = min(197, m["frames"] - start)
        shutil.copy(prepared / "prompt.json", seq)
        for path, name in [
            (d / "frames/%08d.jpg", "input_video"),
            (prepared / "quad/%08d.png", "quadmask_0"),
        ]:
            ff(
                "-framerate",
                m["rate"],
                "-start_number",
                start,
                "-i",
                path,
                "-frames:v",
                count,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv444p",
                "-crf",
                0,
                seq / (name + ".mp4"),
            )
    progress(f"Loading VOID Pass 1 · {len(seqs)} windows")
    args = [
        os.getenv("VOID_PYTHON", sys.executable),
        "inference/cogvideox_fun/predict_v2v.py",
        "--config",
        "config/quadmask_cogvideox.py",
        f"--config.data.data_rootdir={work}/inputs",
        "--config.experiment.run_seqs=" + ",".join(seqs),
        f"--config.experiment.save_path={work}/outputs",
        f"--config.video_model.model_name={BASE}",
        f"--config.video_model.transformer_path={WEIGHTS}",
    ]
    with (work / "inference.log").open("w") as log:
        p = subprocess.Popen(
            args,
            cwd=VOID,
            env={**os.environ, "PYTHONPATH": str(VOID)},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        while p.poll() is None:
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                done = len(list((work / "outputs").glob("*_tuple.mp4")))
                progress(
                    f"VOID · {done}/{len(seqs)} windows · {hardware()['free']} GiB free"
                )
    if p.returncode:
        log = (work / "inference.log").read_text(errors="replace")
        raise ValueError(
            "CUDA out of memory"
            if "out of memory" in log.lower()
            else f"VOID failed. See {work}/inference.log"
        )
    for k, name in enumerate(seqs):
        files = [
            x
            for x in (work / "outputs").glob(name + "*.mp4")
            if not x.name.endswith("_tuple.mp4")
            and x.stem[len(name) :][:1] not in "0123456789"
        ]
        if len(files) != 1:
            raise ValueError(f"Expected one VOID output for {name}")
        cap = cv2.VideoCapture(str(files[0]))
        for i in range(k * 197, min(m["frames"], (k + 1) * 197)):
            ok, img = cap.read()
            if not ok or not cv2.imwrite(
                str(frames / f"{i:08}.jpg"),
                cv2.resize(
                    img, (m["width"], m["height"]), interpolation=cv2.INTER_LANCZOS4
                ),
            ):
                raise ValueError("Incomplete VOID output")
        cap.release()
    progress("Encoding MP4 with original audio")
    encode(frames, work / "clean.mp4", m["rate"], d / m["source"])
    (d / "latest").write_text(job)
    return dict(url=f"/api/video/export/{d.name}?job={job}", frames=m["frames"])

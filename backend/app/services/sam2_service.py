import json, os
from functools import lru_cache
import numpy as np
from .video_processor import ROOT
from .mask_manager import save, read

CHECKPOINT = ROOT / "models/sam2/checkpoints/sam2.1_hiera_tiny.pt"


@lru_cache
def predictor(device):
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        str(CHECKPOINT),
        device=device,
    )


class Frames:
    """Keep only the current normalized frame, not an eager T x 1024² tensor."""

    def __init__(self, directory, size):
        self.directory, self.size = directory, size

    def __getitem__(self, i):
        import torch
        from sam2.utils.misc import _load_img_as_tensor

        image, _, _ = _load_img_as_tensor(
            str(self.directory / f"{i:08}.jpg"), self.size
        )
        image = image.float()
        return (
            image - torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        ) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def unload_model():
    from .gpu_manager import release

    predictor.cache_clear()
    release()


def run(d, m, r, progress=None):
    from . import gpu_manager as gpu

    hw = gpu.inspect()
    cuda = (
        hw["compatible"]
        and hw["free"] > gpu.RESERVE
        and os.getenv("SAM_DEVICE", "auto") != "cpu"
    )
    if progress:
        progress("Segmentation · loading SAM 2.1")
    try:
        if cuda:
            try:
                return _run(d, m, r, progress, "cuda")
            except RuntimeError as exc:
                if (
                    "cuda" not in str(exc).lower()
                    and "out of memory" not in str(exc).lower()
                ):
                    raise
            unload_model()
            if progress:
                progress("SAM CUDA failed · retrying on CPU")
        return _run(d, m, r, progress, "cpu")
    finally:
        if progress or cuda:
            unload_model()


def _run(d, m, r, progress, device):
    import torch, tempfile, shutil
    from pathlib import Path

    with torch.inference_mode():
        model = predictor(device)
        # The pinned predictor warms up on frame zero during initialization.
        with tempfile.TemporaryDirectory(dir=d) as first:
            shutil.copyfile(d / "frames/00000000.jpg", Path(first) / "00000000.jpg")
            state = model.init_state(
                first, offload_video_to_cpu=True, offload_state_to_cpu=True
            )
        state["images"] = Frames(d / "frames", model.image_size)
        state["num_frames"] = m["frames"]
        folder = d / "masks" / str(r.object_id)
        folder.mkdir(parents=True, exist_ok=True)
        keys = folder / "keys.json"
        prompts = json.loads(keys.read_text()) if keys.exists() else {}
        if not progress:
            if not r.positive and not r.negative:
                raise ValueError("Add a point")
            prompts[str(r.frame)] = [r.positive, r.negative]
        if not prompts:
            raise ValueError("Select or paint a mask first")
        for k in sorted(prompts, key=lambda k: int(k) == r.frame):
            i = int(k)
            if prompts[k] is None:
                model.add_new_mask(state, i, r.object_id, read(folder / f"{i}.png", m))
            else:
                pos, neg = prompts[k]
                _, _, out = model.add_new_points_or_box(
                    state,
                    i,
                    r.object_id,
                    points=np.array(pos + neg, dtype=np.float32),
                    labels=np.array([1] * len(pos) + [0] * len(neg)),
                )
                if not progress and i == r.frame:
                    save(folder / f"{i}.png", (out[0, 0] > 0).cpu().numpy())
        if not progress:
            keys.write_text(json.dumps(prompts))
            return
        start = min(map(int, prompts))
        for reverse in (False, True):
            if reverse and not start:
                break
            for i, _, out in model.propagate_in_video(
                state, start_frame_idx=start, reverse=reverse
            ):
                if str(i) not in prompts:
                    save(folder / f"{i}.png", (out[0, 0] > 0).cpu().numpy())
                progress(f"Tracking frame {i + 1} / {m['frames']}")

import json, os
from functools import lru_cache
import numpy as np
from .video_processor import ROOT
from .mask_manager import save, read

CHECKPOINT = ROOT / "models/sam2/checkpoints/sam2.1_hiera_tiny.pt"


@lru_cache
def predictor():
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        str(CHECKPOINT),
        device=os.getenv("SAM_DEVICE", "cpu"),
    )


def run(d, m, r, progress=None):
    import torch

    with torch.inference_mode():
        model = predictor()
        state = model.init_state(str(d / "frames"), offload_video_to_cpu=True)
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

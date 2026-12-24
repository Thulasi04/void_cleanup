"""Generate an isolated CPU port without modifying the pinned research sources."""

from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1] / "models"
repo = root / "e2fgvi"
dest = root / "e2_cpu"
for name in (
    "e2fgvi_hq",
    "modules/feat_prop",
    "modules/flow_comp",
    "modules/tfocal_transformer_hq",
    "modules/spectral_norm",
):
    src = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "show",
            f"709cbe319edc21b8a365a28e14cba595a93d62cf:model/{name}.py",
        ],
        text=True,
    )
    src = src.replace("from model.modules.", "from models.e2_cpu.modules.")
    src = src.replace(
        "from mmcv.ops import", "from backend.app.services.e2_ops import"
    ).replace("from mmcv.cnn import", "from backend.app.services.e2_ops import")
    # The generator checkpoint includes all SPyNet weights. Strict loading checks this.
    src = src.replace("from mmcv.runner import load_checkpoint", "").replace(
        "use_pretrain=True", "use_pretrain=False"
    )
    if name == "modules/flow_comp":
        start = src.index("        if use_pretrain:")
        end = src.index("        self.register_buffer", start)
        src = src[:start] + src[end:]
    path = dest / (name + ".py")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Adapted for CPU from MCG-NKU/E2FGVI (CC BY-NC 4.0). See ../e2fgvi.\n" + src
    )

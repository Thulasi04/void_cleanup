"""Dedicated CUDA process. Upstream controls RAFT, LAFC and FGT loading."""

import json
import os
from pathlib import Path
import runpy
import sys
import threading
import torch


def main():
    stats = Path(sys.argv.pop(1))
    reserve = int(float(sys.argv.pop(1)) * 1024**3)
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("CUDA unavailable in FGT environment")
    free, total = torch.cuda.mem_get_info()
    if free <= reserve:
        raise MemoryError("Insufficient free VRAM")
    torch.cuda.set_per_process_memory_fraction((free - reserve) / total)
    stopped = threading.Event()

    def monitor():
        while not stopped.is_set():
            free, _ = torch.cuda.mem_get_info()
            data = dict(
                free=free,
                allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                peak=torch.cuda.max_memory_reserved(),
            )
            part = stats.with_suffix(".part")
            part.write_text(json.dumps(data))
            part.replace(stats)
            if free < reserve:
                print("FGT VRAM reserve breached", file=sys.stderr, flush=True)
                os._exit(86)
            stopped.wait(0.25)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    script = str(Path.cwd() / "video_inpainting.py")
    sys.path.insert(0, str(Path.cwd()))
    sys.argv[0] = script
    try:
        runpy.run_path(script, run_name="__main__")
        torch.cuda.synchronize()
    finally:
        stopped.set()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()

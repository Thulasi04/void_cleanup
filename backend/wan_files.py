"""Pinned upstream model inventory, shared by the API and isolated GPU environment."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/Wan2.1"
PYTHON = SOURCE / ".venv/bin/python"
MODEL = "Wan-AI/Wan2.1-VACE-1.3B"
DIRECTORY = (ROOT / Path(os.getenv("VACE_MODEL_DIR") or "models/Wan2.1-VACE-1.3B").expanduser()).resolve()
MANIFEST = json.loads(Path(__file__).with_name("wan_manifest.json").read_text())


def missing():
    return [name for name, (size, _) in MANIFEST["files"].items()
            if not (DIRECTORY / name).is_file() or (DIRECTORY / name).stat().st_size != size]


def verify(download=False, report=print):
    invalid = missing()
    for name, (size, expected) in MANIFEST["files"].items():
        path = DIRECTORY / name
        def valid():
            if not path.is_file() or path.stat().st_size != size:
                return False
            digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f"blob {size}\0".encode())
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest() == expected

        report(f"Checking {name}")
        if name not in invalid and valid():
            continue
        if not download:
            raise ValueError(f"Missing or damaged {name}. Download VACE weights.")
        from huggingface_hub import hf_hub_download
        report(f"Downloading {name}")
        hf_hub_download(MODEL, filename=name, revision=MANIFEST["revision"],
                        local_dir=DIRECTORY, force_download=path.exists())
        if not valid():
            raise ValueError(f"VACE checksum failed for {name}. Retry the download.")


if __name__ == "__main__":
    verify(download=True)
    print("Verified", DIRECTORY)

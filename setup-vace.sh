#!/bin/sh
set -eu
cd "$(dirname "$0")"
repo=models/Wan2.1
revision=9737cba9c1c3c4d04b33fcad41c111989865d315
if [ ! -d "$repo" ]; then
    git clone https://github.com/Wan-Video/Wan2.1.git "$repo"
    git -C "$repo" checkout --detach "$revision"
fi
if [ "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]; then
    echo "Expected Wan2.1 revision $revision. Check the existing checkout." >&2
    exit 1
fi
if [ "${1:-}" = source ]; then exit 0; fi
test "$(uname -s)" = Linux || { echo "Use NVIDIA Linux or WSL2 for inference."; exit 1; }
nvidia-smi
test -x "$repo/.venv/bin/python" || uv venv --python 3.11 "$repo/.venv"
py="$repo/.venv/bin/python"
uv pip install --python "$py" torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$py" -r backend/vace-requirements.txt
"$py" -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(), torch.cuda.mem_get_info()); print(torch.ones(1,device="cuda").sum().item())'
MAX_JOBS="${MAX_JOBS:-2}" uv pip install --python "$py" --no-build-isolation flash-attn==2.8.3
uv pip check --python "$py"
(cd "$repo" && .venv/bin/python -c 'import decord,flash_attn,wan; print(wan.WanVace)')
"$py" backend/wan_files.py

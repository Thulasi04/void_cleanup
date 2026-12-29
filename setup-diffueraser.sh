#!/bin/sh
set -eu
cd "$(dirname "$0")"
test "$(uname -s)" = Linux || { echo "Run on the NVIDIA Linux or WSL2 machine."; exit 1; }
nvidia-smi
repo=models/diffueraser
revision=8e6f279ac7531e27ad1849c6f8dab5372a8597e7
if [ ! -d "$repo" ]; then
    git clone https://github.com/lixiaowen-xw/diffueraser.git "$repo"
    git -C "$repo" checkout --detach "$revision"
fi
if [ "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]; then
    echo "Expected DiffuEraser commit $revision. Check the existing checkout." >&2
    exit 1
fi
test -x "$repo/.venv/bin/python" || uv venv --python 3.11 "$repo/.venv"
py="$repo/.venv/bin/python"
uv pip install --python "$py" torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$py" -r backend/diffueraser-requirements.txt
uv pip check --python "$py"
"$py" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_arch_list()); print(torch.ones(1, device="cuda").sum().item(), torch.cuda.mem_get_info())'
(cd "$repo" && .venv/bin/python -c 'import run_diffueraser')
"$py" backend/download_diffueraser.py
"$py" -c 'from backend.diffueraser_worker import missing; error=missing(); print(error or "Weight layout present. Run Test Resolution."); raise SystemExit(bool(error))'

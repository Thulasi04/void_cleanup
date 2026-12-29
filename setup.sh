#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p models
checkout() {
    if [ ! -d "models/$1/.git" ]; then
        git clone "https://github.com/$2.git" "models/$1"
        git -C "models/$1" checkout "$3"
    fi
    test "$(git -C "models/$1" rev-parse HEAD)" = "$3" || { echo "Unexpected $1 revision. Check local changes."; exit 1; }
}
checkout sam2 facebookresearch/sam2 2b90b9f5ceec907a1c18123530e92e794ad901a4

test -x .venv/bin/python || uv venv --python 3.11
if [ "${1:-}" = office ]; then
    uv pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
    SAM2_BUILD_CUDA=0 uv pip install -r backend/requirements.txt -e models/sam2
elif [ "${1:-}" = cuda ]; then
    uv pip install torch torchvision --index-url "https://download.pytorch.org/whl/${TORCH_CUDA_INDEX:-cu128}"
    SAM2_BUILD_CUDA=0 uv pip install -r backend/requirements.txt -e models/sam2
else
    SAM2_BUILD_CUDA=0 uv pip install -r backend/requirements.txt torch torchvision -e models/sam2
fi
weight=models/sam2/checkpoints/sam2.1_hiera_tiny.pt
if [ ! -s "$weight" ]; then
    curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -o "$weight.part"
    mv "$weight.part" "$weight"
fi
mkdir -p models/lama
lama=models/lama/lama_fp32.onnx
if [ ! -s "$lama" ]; then
    curl -fL https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx -o "$lama.part"
    echo "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6  $lama.part" | shasum -a 256 -c -
    mv "$lama.part" "$lama"
fi
cd frontend
npm ci
npm run build
cd ..

#!/bin/sh
# Optional non-commercial research model. See models/e2fgvi/LICENSE*
set -eu
cd "$(dirname "$0")"
mkdir -p models
repo=models/e2fgvi
rev=709cbe319edc21b8a365a28e14cba595a93d62cf
if [ ! -d "$repo/.git" ]; then
    git clone --depth 1 https://github.com/MCG-NKU/E2FGVI.git "$repo"
    git -C "$repo" fetch --depth 1 origin "$rev"
    git -C "$repo" checkout "$rev"
fi
test "$(git -C "$repo" rev-parse HEAD)" = "$rev"
.venv/bin/python backend/prepare_e2.py
file=models/e2fgvi-hq.pth
digest=afff989d41205598a79ce24630b9c83af4b0a06f45b137979a25937d94c121a5
if [ ! -f "$file" ]; then
    curl -fLsS --retry 2 https://huggingface.co/ZhihaoLI/E2FGVI-HQ/resolve/f170033639d459db777ae28007205e41f123889b/E2FGVI-HQ-CVPR22.pth -o "$file.part"
    echo "$digest  $file.part" | shasum -a 256 -c -
    mv "$file.part" "$file"
fi
echo "$digest  $file" | shasum -a 256 -c -

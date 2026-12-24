#!/bin/sh
set -eu
cd "$(dirname "$0")"
repo=models/fgt
revision=b6b01e3fc82931e050cf4d7062f3879f70677bad
if [ ! -d "$repo/.git" ]; then
    git clone https://github.com/hitachinsk/FGT.git "$repo"
    git -C "$repo" checkout "$revision"
fi
test "$(git -C "$repo" rev-parse HEAD)" = "$revision" || { echo "Unexpected FGT revision"; exit 1; }
uv pip install --python .venv/bin/python -r backend/fgt-requirements.txt
fetch_weight() {
    path="$repo/$1/checkpoint/$2"
    mkdir -p "$(dirname "$path")"
    if [ ! -s "$path" ]; then
        curl -fL --silent --show-error --retry 2 "https://huggingface.co/hitachinsk/FGT/resolve/main/$2" -o "$path.part"
        if [ -n "$3" ]; then echo "$3  $path.part" | shasum -a 256 -c -; fi
        mv "$path.part" "$path"
    fi
    if [ -n "$3" ]; then echo "$3  $path" | shasum -a 256 -c -; fi
}
fetch_weight LAFC LAFC_config.yaml ''
fetch_weight FGT FGT_config.yaml ''
fetch_weight LAFC lafc.pth.tar 71d502d6bcd877f46cc08c4f2f80c48c95759c523de022f90295533125bcd65f
fetch_weight FGT fgt.pth.tar 41352263b2d14aec73f0dcf75c4bf5155ddb23404aba6f023a0300aadfd7672f

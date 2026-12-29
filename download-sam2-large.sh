#!/bin/sh
set -eu
cd "$(dirname "$0")"
dir=models/sam2/checkpoints
test -d "$dir" || { echo "Run ./setup.sh first to install SAM 2.1." >&2; exit 1; }
file="$dir/sam2.1_hiera_large.pt"
sha=2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318
verify_checkpoint() {
    printf '%s  %s\n' "$sha" "$1" | shasum -a 256 -c -
}
if [ -f "$file" ]; then
    verify_checkpoint "$file"
    exit 0
fi
tmp=$(mktemp "$file.XXXXXXXX")
trap 'rm -f "$tmp"' EXIT
curl -fL --retry 3 --speed-limit 10000 --speed-time 60 \
    https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt \
    -o "$tmp"
verify_checkpoint "$tmp"
mv "$tmp" "$file"

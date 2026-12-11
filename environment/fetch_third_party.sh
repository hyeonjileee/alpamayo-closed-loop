#!/usr/bin/env bash
# Download the third-party code the driver images carry but this repository does not (public sources, no login):
#   OUT/vendor/       torchao 0.14.1 wheel, unpacked the way the image has it (/app/jm_fixed32/vendor)
#   OUT/dinov3_repo/  facebookresearch/dinov3 at 6876159a11b4df116f30f667f8c9888617df0751 (dinov3/ + LICENSE.md)
# Needs uv (https://docs.astral.sh/uv/) and git. environment/assemble.py checks every file's sha256.
# usage: environment/fetch_third_party.sh [OUT_DIR]   (default build/third_party)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out=${1:-$ROOT/build/third_party}
mkdir -p "$out"
# torchao: the image copy was installed with `uv pip install --target` (INSTALLER = "uv").
uv pip install --quiet --no-deps --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
  --target "$out/vendor" torchao==0.14.1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone --quiet https://github.com/facebookresearch/dinov3.git "$tmp/dinov3"
git -C "$tmp/dinov3" checkout --quiet 6876159a11b4df116f30f667f8c9888617df0751
rm -rf "$out/dinov3_repo"
mkdir -p "$out/dinov3_repo"
cp -r "$tmp/dinov3/dinov3" "$tmp/dinov3/LICENSE.md" "$out/dinov3_repo/"
find "$out" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "third-party files in $out"

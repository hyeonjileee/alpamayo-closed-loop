#!/usr/bin/env bash
# Build the V1 and V2 driver images from this repository. Needs Docker with BuildKit; building needs no GPU.
#
#   environment/build_images.sh base ALPASIM_DIR ARTIFACT_DIR       -> vail/base:9177bd0
#   environment/build_images.sh v1   [WEIGHTS_DIR] [THIRD_PARTY]     -> vail/v1:20260923   (FROM base)
#   environment/build_images.sh v2   [WEIGHTS_DIR] [THIRD_PARTY]     -> vail/v2:20261031   (FROM v1)
#
# ALPASIM_DIR   NVlabs/alpasim checkout at 9177bd0bec547d7516cc77d1864e943780ef7e7a: the AlpaSim driver-side packages
#               inside the submitted images. (The simulator and scorer run from 1b024f0, see scripts/run_eval.sh.)
# ARTIFACT_DIR  the W8 artifact made by src/vail_alpasim/training/quantization/run_export.py; it must be identical
#               to the submitted one, unless ALPAMAYO15_W8_MANIFEST_SHA256 is set (see check_artifact.py)
# WEIGHTS_DIR   default weights/ (scripts/download_weights.sh --all); files are matched by sha256
# THIRD_PARTY   default build/third_party (environment/fetch_third_party.sh)
# Override the tags with BASE_TAG, V1_TAG, V2_TAG.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/.." && pwd)"
BASE_TAG=${BASE_TAG:-vail/base:9177bd0}
V1_TAG=${V1_TAG:-vail/v1:20260923}
V2_TAG=${V2_TAG:-vail/v2:20261031}
what=${1:?usage: build_images.sh base|v1|v2 ...}
ctx=$(mktemp -d "${TMPDIR:-/tmp}/vail-ctx.XXXXXX")
trap 'rm -rf "$ctx"' EXIT
case "$what" in
  base)
    alpasim=${2:?ALPASIM_DIR}; artifact=${3:?ARTIFACT_DIR}
    test "$(git -C "$alpasim" rev-parse HEAD)" = 9177bd0bec547d7516cc77d1864e943780ef7e7a \
      || { echo "ALPASIM_DIR must be checked out at 9177bd0bec547d7516cc77d1864e943780ef7e7a" >&2; exit 1; }
    # identical to the submitted artifact, or explicitly accepted by its own manifest checksum (check_artifact.py)
    python3 "$root/src/vail_alpasim/training/quantization/check_artifact.py" "$artifact" \
      || { [ -n "${ALPAMAYO15_W8_MANIFEST_SHA256:-}" ] \
           && echo "building on a W8 artifact that differs from the submitted one (ALPAMAYO15_W8_MANIFEST_SHA256 set)" >&2; } \
      || exit 1
    mkdir -p "$ctx/artifacts"
    git -C "$alpasim" archive --format=tar --prefix=alpasim/ HEAD | tar -x -C "$ctx"
    cp "$here/requirements-driver.lock" "$ctx/"
    cp -al "$artifact" "$ctx/artifacts/alpamayo15_w8_bf16_lm_head_prequantized" 2>/dev/null \
      || cp -a "$artifact" "$ctx/artifacts/alpamayo15_w8_bf16_lm_head_prequantized"
    DOCKER_BUILDKIT=1 docker build -f "$here/Dockerfile.base" -t "$BASE_TAG" "$ctx" ;;
  v1|v2)
    weights=${2:-$root/weights}; third=${3:-$root/build/third_party}
    python3 "$here/assemble.py" "$what" --weights "$weights" --third-party "$third" --out "$ctx" ${ASSEMBLE_ARGS:-}
    if [ "$what" = v1 ]; then
      DOCKER_BUILDKIT=1 docker build --build-arg BASE="$BASE_TAG" -f "$here/Dockerfile.v1" -t "$V1_TAG" "$ctx"
      python3 "$here/verify_image.py" v1 "$V1_TAG"
    else
      DOCKER_BUILDKIT=1 docker build --build-arg V1="$V1_TAG" -f "$here/Dockerfile.v2" -t "$V2_TAG" "$ctx"
      python3 "$here/verify_image.py" v2 "$V2_TAG"
    fi ;;
  *) echo "unknown target $what" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
# Download the model weights into weights/ (git-ignored) and check every file against scripts/weights.sha256.
#
#   bash scripts/download_weights.sh               # our trained weights (GitHub Release) + torchvision encoders
#   bash scripts/download_weights.sh --alpamayo    # + Alpamayo 1.5 10B from Hugging Face (needs HF_TOKEN)
#   bash scripts/download_weights.sh --dinov3      # + DINOv3 ConvNeXt-T (needs DINOV3_URL, see below)
#   bash scripts/download_weights.sh --all         # all of the above
#
# Sources
#   our weights   GitHub Release "weights-v1" of this repository: action-expert LoRA (HIL-DAgger G1, step 225),
#                 Safety Vision v1.5 + E6 road-edge branch (+ v1.4, the v1.5 base kept in the V2 image),
#                 small_weights.tar.gz = CoC-CFG Q networks (4 seeds), 5 vision heads, value-function files.
#                 LoRA: Alpamayo 1.5 derivative, OpenMDW-1.1. Safety Vision / heads: trained on DINOv3, DINOv3 License.
#   Alpamayo 1.5  nvidia/Alpamayo-1.5-10B at revision 7aba8293c09993f2e125c6819df05d7fa3e873ea (gated: accept the
#                 model license on Hugging Face, then export HF_TOKEN=<read token>; read from the environment only).
#   DINOv3        Meta does not allow re-hosting. Request access at https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
#                 and export DINOV3_URL=<the download URL Meta sends for dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth>.
#   torchvision   ImageNet ConvNeXt-T and ResNet-18 from download.pytorch.org (public).
# The W8 (INT8 weight-only) bundle is not downloaded: it is exported from Alpamayo 1.5, see README "Reproduction".
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
W="$ROOT/weights"
REPO="${RELEASE_REPO:-hyeonjileee/alpamayo-closed-loop}"
TAG="${WEIGHTS_TAG:-weights-v1}"
BASE="https://github.com/$REPO/releases/download/$TAG"
A15_REV="7aba8293c09993f2e125c6819df05d7fa3e873ea"

want_alpamayo=0; want_dinov3=0
for a in "$@"; do
  case "$a" in
    --alpamayo) want_alpamayo=1 ;;
    --dinov3) want_dinov3=1 ;;
    --all) want_alpamayo=1; want_dinov3=1 ;;
    -h|--help) sed -n 2,22p "$0"; exit 0 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

fetch() {  # url dest
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 -o "$2.part" "$1"
  mv "$2.part" "$2"
}

# 1. our weights (GitHub Release)
fetch "$BASE/lora_g1s225.pt" "$W/jm_sft/lora.pt"
fetch "$BASE/safety_vision_v1.5.pt" "$W/jm_sft/vm/vm_v1.5.pt"
fetch "$BASE/safety_vision_e6_deep.pt" "$W/jm_sft/vm/vm_e6_deep.pt"
fetch "$BASE/safety_vision_v1.4.pt" "$W/jm_sft/vm/vm_v1.4.pt"
if [ ! -s "$W/jm_sft/vf_model.npz" ]; then
  fetch "$BASE/small_weights.tar.gz" "$W/_small_weights.tar.gz"
  tar -xzf "$W/_small_weights.tar.gz" -C "$W"
  rm -f "$W/_small_weights.tar.gz"
fi

# 2. torchvision ImageNet encoders (public)
fetch https://download.pytorch.org/models/convnext_tiny-983f1562.pth "$W/jm_sft/convnext_tiny-983f1562.pth"
fetch https://download.pytorch.org/models/resnet18-f37072fd.pth "$W/jm_sft/resnet18-f37072fd.pth"

# 3. DINOv3 ConvNeXt-T (Meta, access request)
if [ "$want_dinov3" = 1 ]; then
  : "${DINOV3_URL:?export DINOV3_URL=<URL from the Meta DINOv3 access email> (see the header of this script)}"
  fetch "$DINOV3_URL" "$W/jm_sft/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
fi

# 4. Alpamayo 1.5 10B (Hugging Face, gated)
if [ "$want_alpamayo" = 1 ]; then
  : "${HF_TOKEN:?export HF_TOKEN=<read token> after accepting the nvidia/Alpamayo-1.5-10B license on Hugging Face}"
  python3 -c "import huggingface_hub" 2>/dev/null || { echo "pip install 'huggingface_hub>=0.24'" >&2; exit 1; }
  python3 - "$W/alpamayo-1.5-10b" "$A15_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
# token: huggingface_hub reads HF_TOKEN from the environment
snapshot_download("nvidia/Alpamayo-1.5-10B", revision=sys.argv[2], local_dir=sys.argv[1])
print("Alpamayo 1.5 ->", sys.argv[1])
PY
fi

# 5. checksums of every file that is present
cd "$ROOT"
grep -v '^#' scripts/weights.sha256 | while read -r sum f; do
  if [ -e "$f" ]; then echo "$sum  $f"; else echo "not downloaded (optional): $f" >&2; fi
done | sha256sum -c -
echo "weights OK in $W"

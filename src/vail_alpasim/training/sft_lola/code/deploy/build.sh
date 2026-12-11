#!/usr/bin/env bash
# build.sh <lora_final.pt> <tag> [rank] [alpha]  ->  image jm-a15-b858q3-sft:<tag>
set -euo pipefail
cd "$(dirname "$0")"
cp "$1" overlay/lora.pt
cp ../sft/lora.py overlay/lora.py
R=${3:-16}; A=${4:-$((2*R))}
docker build --build-arg LORA_RANK=$R --build-arg LORA_ALPHA=$A -t "jm-a15-b858q3-sft:$2" .
sha256sum overlay/lora.pt overlay/lora.py | tee "build-$2.sha256"

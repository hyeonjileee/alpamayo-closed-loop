#!/bin/bash
# Start-model (LON-D50) plans on the two G1 eval sets that do not depend on the new data (on-track held-out, LON-D50's old lateral
# held-out), run while the G1 data is built on CPU (GPUs idle 00:05-00:40). g1_train.sh skips an eval whose .npz exists.
#   bash pre_eval_start.sh <set name on|d50> <gpu>
set -u
K=$1; GPU=$2
G=${SFT_ROOT}/analysis/qsel/gdagger; IMG=jm-a15-b858q3-route:20260923-v1; CODE=${HOME}/jm/SFT/sft; LOG=${SFT_ROOT}/dagger/logs
M=${SFT_ROOT}/dagger/manifest; START=${SFT_ROOT}/dagger/runs/lond50/lora_final.pt
case $K in on) MAN=$M/r4b_valon_v6b.parquet ;; d50) MAN=$M/r4c_vallat_D50_v6b.parquet ;; *) echo "unknown set $K"; exit 2 ;; esac
RES=$LOG/gpu_res_g1_pre_${K}_g$GPU
echo $GPU > $RES
docker run --rm --gpus device=$GPU --name g1-ev-pre-$K -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG dagger/eval_dagger.py run --manifest $MAN \
  --lora $START --rank 16 --out $G/eval/${K}_start.npz > $G/logs/ev_${K}_start.log 2>&1
echo "$(date '+%m-%d %H:%M') pre-eval $K done (exit $?)" >> $G/logs/g1_train.out
unlink $RES

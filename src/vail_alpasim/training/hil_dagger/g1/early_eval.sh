#!/bin/bash
# ① first: while G1 trains on GPUs 2-3,
# evaluate the start model on the G1 held-out lateral rows and every saved checkpoint (75, 150, 225) on GPUs 0-1 as soon as it
# appears, with the exact output names / container names g1_train.sh uses (its ev() skips a set whose .npz exists), so after
# training only the final checkpoint is left.   setsid nohup bash early_eval.sh > /dev/null 2>&1 < /dev/null &   log: logs/early_eval.out
set -u
G=${SFT_ROOT}/analysis/qsel/gdagger; GM=$G/manifest; M=${SFT_ROOT}/dagger/manifest; IMG=jm-a15-b858q3-route:20260923-v1
CODE=${HOME}/jm/SFT/sft; LOG=${SFT_ROOT}/dagger/logs; START=${SFT_ROOT}/dagger/runs/lond50/lora_final.pt; Q=$G/logs/early_q
say() { echo "$(date '+%m-%d %H:%M') $*" >> $G/logs/early_eval.out; }
mkdir -p $Q
JOBS="g1lat:start"
for s in 75 150 225; do JOBS="$JOBS g1lat:$s d50:$s on:$s"; done
man_of() { case $1 in g1lat) echo $GM/g1b_vallat.parquet ;; on) echo $M/r4b_valon_v6b.parquet ;; d50) echo $M/r4c_vallat_D50_v6b.parquet ;; esac; }
worker() {   # gpu
  local g=$1 j k s lora out tag
  for j in $JOBS; do
    k=${j%%:*}; s=${j#*:}
    if [ $s = start ]; then lora=$START; out=$G/eval/${k}_start.npz; tag=${k}_start
    else lora=$G/runs/g1/lora_step$s.pt; out=$G/eval/${k}_s$s.npz; tag=${k}_s$s; fi
    mkdir $Q/$tag 2>/dev/null || continue          # claimed by the other worker
    [ -f $out ] && continue
    until [ -f $lora ] && [ $(( $(date +%s) - $(stat -c %Y $lora) )) -gt 20 ]; do
      grep -q "training FAILED\|G1_TRAIN_DONE" $G/logs/g1_train.out 2>/dev/null && [ ! -f $lora ] && { say "$tag: no checkpoint, skipped"; continue 2; }
      sleep 30; done
    echo $g > $LOG/gpu_res_g1_early_g$g
    say "$tag on GPU $g"
    docker run --rm --gpus device=$g --name g1-ev-$tag -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG dagger/eval_dagger.py run --manifest $(man_of $k) \
      --lora $lora --rank 16 --out $out > $G/logs/ev_$tag.log 2>&1
    say "$tag done (exit $?)"
    unlink $LOG/gpu_res_g1_early_g$g
  done
}
worker 0 & sleep 5; worker 1 & wait
say "early evals finished"

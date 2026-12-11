#!/bin/bash
# Traffic-light head (JEV_LIGHT_LABELS.md): light_train.py (head-only on the frozen vision v1.4) on ONE local GPU, at the
# back of the GPU queue: starts only when (1) the Jev labels exist (jev_light/labels.parquet), (2) the vision stage-2 chain (chain_X*.sh,
# its training / evals / bench / val182 table) has exited, (3) nobody holds a gpu_res_* reservation and (4) a GPU is free twice 2 min apart
# (no docker container bound, no compute process, < 2 GB used) - a queued runner of another session that starts within those 2 min goes
# first. Holds gpu_res_vmL_g<N> until this script exits (trap).
#   1. train 3 epochs x 24k clips, bs 5, lr 3e-4, clips with an R / G / Y end drawn 3x; best = lowest val_in loss (training scenes)
#   2. eval best on val_in / h3 / b2hold (dg6 holdouts, Jev-consensus labels) and eval_light (+ the Claude-reviewed subset) if it exists
#   3. cost: light_bench.py (v1.4 predict without / with the head, same process, 2 rounds each)
#   setsid nohup bash chain_L.sh > ${SFT_ROOT}/vf_frames/vm_runs/L_v14_light/chain.out 2>&1 < /dev/null &
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs
V=${SFT_ROOT}/analysis/qsel/gate/vf/ctx_fv2b; NAME=L_v14_light; R=${SFT_ROOT}/vf_frames/vm_runs/$NAME; LOG=$R/chain.log
J=${SFT_ROOT}/vf_frames/vm_runs/vm_v15/jev_light; V14=${SFT_ROOT}/share/vision_module_v1/weights/vm_v1.4.pt
BA=${SFT_ROOT}/lond_r3/b05/c0036/rollouts/clipgt-d973bef0-7650-4f26-9581-bfb7bef29312/55491eca-cbe1-11f1-8402-71d7ee5e0705/rollout.asl
ENC="--repo $V/dinov3_repo --weights $V/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
mkdir -p $R
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $LOG; }
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{if eq .Count -1}}all {{end}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c 2>/dev/null; done | tr ',' ' '; }
isfree() { local g=$1; echo " $(bound) " | grep -qwE "$g|all" && return 1; ls $L/gpu_res_* > /dev/null 2>&1 && return 1
           [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g)" ] || return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
xrun() { ps -eo args | grep -E "[c]hain_X[0-9]*\.sh" > /dev/null; }
G=""; trap '[ -n "$G" ] && rm -f ${SFT_ROOT}/dagger/logs/gpu_res_vmL_g$G' EXIT
say "queued: waiting for labels.parquet, chain_X* to exit, no gpu_res_* and a free GPU twice 2 min apart"
while true; do
  if [ -s $J/labels.parquet ] && ! xrun; then
    for g in 0 1 2 3; do
      if isfree $g; then sleep 120; if isfree $g && ! xrun; then G=$g; break 2; fi; fi
    done
  fi
  sleep 60
done
exec 9>$L/gpu_pick.lock; flock 9
if isfree $G; then echo $G > $L/gpu_res_vmL_g$G; else flock -u 9; say "STOP: GPU $G taken at the last moment"; G=""; exit 1; fi
flock -u 9
say "GPU $G reserved; training $NAME"
cd $P
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=2 nice -n 19 $PY light_train.py --out $R --init $V14 $ENC --epochs 3 --clips 24000 --bs 5 --lr 3e-4 --workers 8 \
    > $R/stdout.log 2>&1
grep -q TRAIN_DONE $R/train.log || { say "STOP: training failed ($(tail -3 $R/stdout.log | tr '\n' ' '))"; exit 1; }
say "TRAIN_DONE; $(grep -E 'EPOCH|best ->' $R/train.log | cut -c16- | tr '\n' ';')"
SPL="val_in h3 b2hold"; [ -s $J/eval_light.parquet ] && SPL="$SPL eval_light eval_light_claude"
CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=2 nice -n 19 $PY light_train.py --out $R --init $V14 $ENC --eval-only $R/best.pt --eval-splits $SPL --workers 8 \
    > $R/eval_stdout.log 2>&1
say "eval: $(grep -E 'EVAL ' $R/train.log | cut -c16- | tr '\n' ';')"
for i in 1 2; do CUDA_VISIBLE_DEVICES=$G nice -n 19 $PY light_bench.py --ckpt $V14 --head $R/best.pt --asl $BA $ENC 2>&1 | grep -v Warning; done > $R/bench.txt
say "bench: $(grep -h 'added' $R/bench.txt | tr '\n' ';')"
rm -f $L/gpu_res_vmL_g$G; G=""
say "GPU released; L_DONE"

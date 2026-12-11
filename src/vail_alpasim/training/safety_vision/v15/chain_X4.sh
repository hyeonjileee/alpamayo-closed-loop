#!/bin/bash
# chain_X4.sh = chain_X.sh on every free local GPU (10-28 18:3x: chain_X.sh got GPU 2 at 18:29 and trained at 15.8 clips/s = ~95 min,
# while GPUs 0, 1, 3 sat idle with no reservation or queued runner of anyone; stopped after 3 min, restarted here). Same model, labels,
# selection and evals; training as the v1.4 painted-lead arm: DDP over the N free GPUs x bs 5, 4 epochs x 40k clips, lr 3e-4.
# Reservations gpu_res_vmX_g<N> for every GPU used, released by the trap / as each GPU's last step ends. (18:36 first launch reserved only
# GPU 0: isfree() refused any gpu_res_* incl. this chain's own; now another session's reservation blocks, our own only its GPU.)
# Vision v1.5 stage 2: the x query (vm_spec.X_FIELDS: fixed-label road edges, crossing car, closing / TTC < 2 s)
# trained head-only on the frozen v1.4 (vm_v1.4.pt) on the free local GPUs, at the back of the GPU queue: waits until the other session's chain
# (its eval jobs) has left the GPUs: no gpu_res_* reservation of anyone, then the first GPU free twice 2 min apart (no docker container
# bound, < 2 GB used, no compute process) - a queued runner of another session that starts within those 2 min goes first - and holds
# gpu_res_vmX_g<N> until this script exits (trap). (First version also waited for after_all2.sh, which only does CPU / remote work after
# its trainings: dropped 17:4x so the GPUs do not idle behind it.)
#   1. train 4 epochs x 40k clips, bs 5 per GPU, lr 3e-4, clips with a crossing car / TTC < 2 s / edge < 2 m drawn 3x (--x-weight 2); best = lowest
#      val_in loss (training scenes only)
#   2. vm_eval on val_in / h3 / b2hold (dg6 holdouts, never trained on) -> eval_x.py (v1.5 vs v1.4 on the same frames)
#   3. cost: vm_bench v1.4 vs v1.5 twice each on the same GPU (VRAM, time per predict)
#   4. val182 once: the GT-follow drives of the 182 val182 scenes (vm_table_v15.py every 4th request = 0.4 s) -> label_gf182.py -> eval_x.py
#   setsid nohup bash chain_X4.sh > ${SFT_ROOT}/vf_frames/vm_runs/X_v14_xsep4/chain.out 2>&1 < /dev/null &
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs
V=${SFT_ROOT}/analysis/qsel/gate/vf/ctx_fv2b; IX=${SFT_ROOT}/vf_frames/vm5; NAME=X_v14_xsep4; R=${SFT_ROOT}/vf_frames/vm_runs/$NAME; LOG=$R/chain.log
V14=${SFT_ROOT}/share/vision_module_v1/weights/vm_v1.4.pt; GF=${SFT_ROOT}/vf_frames/vm_runs/vm_v15/gf182
BA=${SFT_ROOT}/lond_r3/b05/c0036/rollouts/clipgt-d973bef0-7650-4f26-9581-bfb7bef29312/55491eca-cbe1-11f1-8402-71d7ee5e0705/rollout.asl
ENC="--repo $V/dinov3_repo --weights $V/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
mkdir -p $R
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $LOG; }
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{if eq .Count -1}}all {{end}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c 2>/dev/null; done | tr ',' ' '; }
isfree() { local g=$1; echo " $(bound) " | grep -qwE "$g|all" && return 1; ls $L/gpu_res_* 2>/dev/null | grep -qv gpu_res_vmX_ && return 1
           [ -e $L/gpu_res_vmX_g$g ] && return 1
           [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g)" ] || return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
GS=""; trap 'for g in $GS; do rm -f ${SFT_ROOT}/dagger/logs/gpu_res_vmX_g$g; done' EXIT
say "chain_X4: queued: waiting for no gpu_res_* and free GPUs (all free GPUs, checked twice 2 min apart)"
while true; do
  F1=""; for g in 0 1 2 3; do isfree $g && F1="$F1 $g"; done
  if [ -n "$F1" ]; then sleep 120; F2=""; for g in $F1; do isfree $g && F2="$F2 $g"; done; [ -n "$F2" ] && break; fi
  sleep 60
done
exec 9>$L/gpu_pick.lock; flock 9
for g in $F2; do isfree $g && { echo $g > $L/gpu_res_vmX_g$g; GS="$GS $g"; }; done; flock -u 9
[ -n "$GS" ] || { say "STOP: no GPU left at the last moment"; exit 1; }
set -- $GS; NG=$#; G=$1; CVD=$(echo $GS | tr ' ' ','); G2=${2:-$1}; G3=${3:-$1}; G4=${4:-$1}
say "GPUs $CVD reserved; training $NAME on $NG GPU(s)"
cd $P
CUDA_VISIBLE_DEVICES=$CVD OMP_NUM_THREADS=2 nice -n 19 $PY -m torch.distributed.run --nproc_per_node $NG --master_port 29719 vm_train.py --frames ${SFT_ROOT}/vf_frames \
    --index $IX --out $R $ENC --epochs 4 --clips 40000 --bs 5 --lr 3e-4 --workers 8 --ft-blocks 9 --l1-mean 1.0 --ego-weight --lane-sep --pl-sep \
    --x-sep --x-weight 2 --init $V14 > $R/stdout.log 2>&1
grep -q TRAIN_DONE $R/train.log || { say "STOP: training failed ($(tail -3 $R/stdout.log | tr '\n' ' '))"; exit 1; }
say "TRAIN_DONE; $(grep -E '^.{15}X EPOCH|best ->' $R/train.log | cut -c16- | tr '\n' ';')"
# the v1.4 calibration on the v1.4 outputs (bit-identical decoder path), x outputs raw
$PY -c "
import torch; a = torch.load('$R/best.pt', map_location='cpu', weights_only=False); b = torch.load('$V14', map_location='cpu', weights_only=False)
a['calib'] = b['calib']; torch.save(a, '$R/best_cal.pt'); print('epoch', a['epoch'])" >> $LOG 2>&1
ev() { CUDA_VISIBLE_DEVICES=$2 nice -n 19 $PY vm_eval.py --ckpt $R/best.pt --split $1 --out $R/pred_$1.npz --index $IX --frames ${SFT_ROOT}/vf_frames $ENC --workers 8 > $R/eval_$1.log 2>&1
       $PY -I eval_x.py npz $R/pred_$1.npz $IX --name "$1 (dg6 holdout, best = lowest val_in loss)" > $R/EVAL_X_$1.md 2>> $LOG; }
ls $GF/*/rollouts/*/*/rollout.asl > $R/gf182_asl.txt
ev val_in $G & ev h3 $G2 & ev b2hold $G3 &
CUDA_VISIBLE_DEVICES=$G4 nice -n 19 $PY -I vm_table_v15.py --ckpt $R/best_cal.pt --asl-list $R/gf182_asl.txt --out $R/table_gf182.parquet --every 4 $ENC > $R/table_gf182.log 2>&1 &
wait
say "holdout evals and val182 table done ($(tail -1 $R/table_gf182.log | cut -c1-120))"
for g in $GS; do [ $g != $G ] && rm -f $L/gpu_res_vmX_g$g; done; GS=$G
for ck in $V14 $R/best_cal.pt $V14 $R/best_cal.pt; do CUDA_VISIBLE_DEVICES=$G nice -n 19 $PY vm_bench.py --ckpt $ck --asl $BA $ENC 2>&1 | grep -v Warning; done > $R/bench.txt
say "bench done: $(grep -h 'time per predict' $R/bench.txt | sed -E 's/.*median ([0-9]+) ms.*/\1/' | tr '\n' ' ')ms"
rm -f $L/gpu_res_vmX_g$G; GS=""
say "GPUs released"
nice -n 19 $PY -I label_gf182.py $R/table_gf182.parquet $R/labels_gf182.parquet --workers 6 > $R/labels_gf182.log 2>&1
$PY -I eval_x.py table $R/table_gf182.parquet $R/labels_gf182.parquet > $R/EVAL_X_val182.md 2>> $LOG
say "X_DONE"

#!/bin/bash
# P4 (D110, via the SFT session 10-10 15:0x): P3 + no acceleration loss on ANY DAgger band (the
# lr 2e-4) + a keep boost x5 on the SFT rows where P2 broke in closed loop (|heading change 5 s| > 15 deg, tags turn /
# +0.235 m at 3 s when slowing at 5-10 m/s; P3 ran past 4 human stops) + keep boost also on SFT rows slowing down at
# up to 55 km/h (a1.6 < -0.5 at < 15.3 m/s: P3 decelerated late at 30-55 km/h too, ${SRV}-53) and lead_closing. P4b = P3 + acceleration off on all bands only.
# Each arm: two GPUs, then dagger_val + pilot_val. Waits for the P3b closed loop (P3_CL_DONE).
# Then (run_p4_cl.sh) the validation-182 closed loop of P4, then P4b.
set -u
IMG=jm-a15-b858q3-route:20260923-v1; CODE=${HOME}/jm/SFT/sft; M=${SFT_ROOT}/dagger/manifest; E=${SFT_ROOT}/dagger/eval
LOG=${SFT_ROOT}/dagger/logs; R=${SFT_ROOT}/dagger/runs; WK=${SFT_ROOT}/runs/v2_WK/lora_final.pt
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c; done | tr ',' ' '; }
reserved() { cat $LOG/gpu_res_* 2>/dev/null | tr ',' ' '; }
isfree() { local g=$1; bound | grep -qw "$g" && return 1; reserved | grep -qw "$g" && return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
COMMON="--init-lora $WK --batch 8 --objective q3_fm --curv-speed-ref 5 --curv-speed-max 25 --curv-on all \
    --dagger-manifest $M/mini_r0_v4.parquet --dagger-labels $M/mini_r0_v4.labels.npz --dagger-frac 0.5 --samples 6000 \
    --lr 2e-4 --save-every 75 --keep-weight 1.0 --keep-on sft --keep-ref $WK --keep-channels both \
    --keep-boost 5 --keep-boost-heading 15 --keep-boost-speed 1.944 --dagger-accel-off-bands ABCDEF"
arm() {   # name, extra train_dagger.py arguments
  local name=$1; shift
  local G="" g1 g2
  exec 9>$LOG/gpu_pick.lock
  while [ -z "$G" ]; do
    flock 9
    local c=""; for g in 1 2 3 0; do isfree $g && c="$c $g"; done
    c=$(echo $c | awk '{if (NF >= 2) print $1 "," $2}')
    if [ -n "$c" ]; then
      sleep 60
      if isfree ${c%%,*} && isfree ${c##*,}; then G=$c; echo ${G%%,*} > $LOG/gpu_res_${name}_a; echo ${G##*,} > $LOG/gpu_res_${name}_b; fi
    fi
    flock -u 9
    [ -z "$G" ] && sleep 30
  done
  g1=${G%%,*}; g2=${G##*,}
  echo "$(date '+%H:%M') $name: train on GPUs $G"
  docker run --rm --gpus "\"device=$G\"" --ipc=host --name $name-train -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} \
      -w /work/sft -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG -m torch.distributed.run \
      --nproc_per_node 2 dagger/train_dagger.py $COMMON "$@" --out $R/$name > $LOG/${name}_train.log 2>&1
  echo "$(date '+%H:%M') $name: training done rc=$?"
  ( docker run --rm --gpus device=$g1 --name $name-dv -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG dagger/eval_dagger.py run \
      --manifest $M/dagger_val_wk_v4.parquet --lora $R/$name/lora_final.pt --out $E/dv4_$name.npz > $LOG/${name}_dv.log 2>&1
    echo "$(date '+%H:%M') $name: dagger_val done rc=$?"; rm -f $LOG/gpu_res_${name}_a ) &
  ( docker run --rm --gpus device=$g2 --name $name-pilot -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG eval_openloop.py \
      --manifest ${SFT_ROOT}/manifest.parquet --subset pilot_val --lora $R/$name/lora_final.pt --rank 16 \
      --out $E/${name}_pilotval.parquet > $LOG/${name}_pilot.log 2>&1
    echo "$(date '+%H:%M') $name: pilot_val done rc=$?"; rm -f $LOG/gpu_res_${name}_b ) &
  wait
}
until grep -q P3_CL_DONE $LOG/p3_cl.out 2>/dev/null; do sleep 60; done
arm p4 --keep-boost-tags turn,gt_lane_change,lead_closing --keep-boost-decel -0.5 --keep-boost-decel-speed 15.3 &
sleep 10
arm p4b --keep-boost-tags turn,gt_lane_change &
wait
echo "$(date '+%H:%M') P4_DONE"

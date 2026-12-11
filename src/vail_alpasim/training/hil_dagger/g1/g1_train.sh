#!/bin/bash
# G1 weak lateral training on the guard-on DAgger data (D257). From LON-D50, the
# R4/R5 lat-phase recipe (steering learned, speed held to LON-D50 on every row, keep as R5) but weaker: dagger-frac 0.30
# (R5 0.50), lr 1e-4 (2e-4), 4,800 draws on 2 GPUs = 300 updates (750), checkpoints every 75. Then the plans of the start model
# and of every checkpoint on: G1 held-out lateral rows (B targets), R4's on-track held-out set (no change wanted there), LON-D50's
# old lateral held-out set. No automatic gate: the pick is made with the user. Waits for logs/G1_DATA_DONE.
# GPUs through isfree() / gpu_pick.lock, reservations gpu_res_g1_* (removed by each step). Log: logs/g1_train.out
set -u
G=${SFT_ROOT}/analysis/qsel/gdagger; GM=$G/manifest; IMG=jm-a15-b858q3-route:20260923-v1; CODE=${HOME}/jm/SFT/sft; D=${SFT_ROOT}/dagger; M=$D/manifest
LOG=$D/logs; PY=${ALPASIM_ROOT}/.venv/bin/python; OUT=$G/logs/g1_train.out; START=$D/runs/lond50/lora_final.pt; STEPS="75 150 225 final"
say() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c 2>/dev/null; done | tr ',' ' '; }
reserved() { cat $LOG/gpu_res_* 2>/dev/null | tr ',' ' '; }
isfree() { local g=$1; bound | grep -qw "$g" && return 1; reserved | grep -qw "$g" && return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
take1() { local tag=$1 g
  while :; do g=$( ( exec 9>$LOG/gpu_pick.lock; flock 9; for x in 0 1 2 3; do if isfree $x; then echo $x > $LOG/gpu_res_g1_${tag}_g$x; echo $x; break; fi; done ) )
    [ -n "$g" ] && { echo $g; return; }; sleep 30; done; }
take2() { local tag=$1 pr
  while :; do pr=$( ( exec 9>$LOG/gpu_pick.lock; flock 9
            for p in "0 1" "2 3" "0 2" "1 3" "0 3" "1 2"; do a=${p% *}; b=${p#* }
              if isfree $a && isfree $b; then echo $a > $LOG/gpu_res_g1_${tag}_g$a; echo $b > $LOG/gpu_res_g1_${tag}_g$b; echo "$a $b"; break; fi; done ) )
    [ -n "$pr" ] && { echo $pr; return; }; sleep 60; done; }
give() { rm -f $LOG/gpu_res_g1_${1}_g*; }
trap 'rm -f $LOG/gpu_res_g1_*' EXIT
dk() { docker run --rm "$@"; }
KEEP="--keep-weight 1.0 --keep-on all --keep-channels both --keep-curv-col keep_curv --keep-boost 5 --keep-boost-heading 15 \
  --keep-boost-speed 1.944 --keep-boost-tags turn,gt_lane_change --dagger-keep-cols"
COMMON="--batch 8 --objective q3_fm --curv-speed-ref 5 --curv-speed-max 25 --curv-on all --lr 1e-4 --save-every 75 \
  --main-accel-off --no-dagger-accel-balance --allow-config-mismatch $KEEP"
ARGS="--init-lora $START --keep-ref $START --manifest $GM/g1b_sft.parquet --dagger-manifest $GM/g1b_dag.parquet --dagger-labels $GM/g1b_dag.labels.npz --dagger-frac 0.30"
say "g1: waiting for G1_DATA_DONE"
until [ -f $G/logs/G1_DATA_DONE ]; do sleep 120; done
sha256sum $GM/g1b_sft.parquet $GM/g1b_dag.parquet $GM/g1b_dag.labels.npz $START $0 > $G/code_sha256_g1.txt
# smoke: 16 draws, the lat phase must show in the start event
g=$(take1 smoke); rm -rf $G/runs/g1_smoke
dk --gpus device=$g --ipc=host --name g1-smoke -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint python $IMG dagger/train_dagger.py $ARGS $COMMON --samples 16 --out $G/runs/g1_smoke > $G/logs/g1_smoke.log 2>&1
give smoke
$PY - "$G/runs/g1_smoke/train.jsonl" <<'PYEOF' >> $OUT 2>&1 || { say "g1: smoke FAILED (logs/g1_smoke.log)"; exit 1; }
import json, sys
L = [json.loads(l) for l in open(sys.argv[1])]
assert any(d.get("event") == "done" for d in L), "no done event"
s0 = [d for d in L if d.get("event") == "start"][0]; lp = s0.get("lat_phase") or {}
assert s0.get("draws_dagger", 0) > 0 and s0.get("dagger_keep_cols"), (s0.get("draws_dagger"), s0.get("dagger_keep_cols"))
assert lp.get("main_accel_off") and lp.get("keep_curv_col") == "keep_curv", lp
st = [d for d in L if d.get("event") == "step"][-1]
print("g1 smoke ok:", {k: st.get(k) for k in ("loss", "loss_accel", "loss_curv", "loss_keep")}, "draws_dagger", s0.get("draws_dagger"), "lat_phase", lp)
PYEOF
say "g1: smoke ok"
read ga gb < <(take2 train)
say "g1: train on GPUs $ga,$gb (4800 draws = 300 updates, lr 1e-4, dagger-frac 0.30)"
dk --gpus "\"device=$ga,$gb\"" --ipc=host --name g1-train -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint python $IMG -m torch.distributed.run --nproc_per_node 2 dagger/train_dagger.py $ARGS $COMMON --samples 4800 --out $G/runs/g1 > $G/logs/g1_train.log 2>&1
give train
grep -q '"event": "done"' $G/runs/g1/train.jsonl 2>/dev/null && [ -f $G/runs/g1/lora_final.pt ] || { say "g1: training FAILED (logs/g1_train.log)"; exit 1; }
say "g1: training done"
ev() {   # tag manifest lora out
  local tag=$1 man=$2 lora=$3 out=$4 g
  [ -f $out ] && return 0
  g=$(take1 ev_$tag)
  dk --gpus device=$g --name g1-ev-$tag -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --entrypoint python $IMG dagger/eval_dagger.py run --manifest $man --lora $lora --rank 16 --out $out > $G/logs/ev_$tag.log 2>&1
  give ev_$tag
}
mkdir -p $G/eval
SETS="g1lat:$GM/g1b_vallat.parquet on:$M/r4b_valon_v6b.parquet d50:$M/r4c_vallat_D50_v6b.parquet"
for kv in $SETS; do k=${kv%%:*}; man=${kv#*:}; [ -f $man ] || continue; ev ${k}_start $man $START $G/eval/${k}_start.npz & sleep 10; done
for s in $STEPS; do for kv in $SETS; do k=${kv%%:*}; man=${kv#*:}; [ -f $man ] || continue
  ev ${k}_s$s $man $([ "$s" = final ] && echo $G/runs/g1/lora_final.pt || echo $G/runs/g1/lora_step$s.pt) $G/eval/${k}_s$s.npz & sleep 10; done; done
wait
say "g1: checkpoint plans done ($(ls $G/eval/*.npz 2>/dev/null | wc -l) files) - pick with the user"
say "G1_TRAIN_DONE"

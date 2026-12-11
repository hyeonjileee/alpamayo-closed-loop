#!/bin/bash
# R3 longitudinal recovery round v2 (D186, D187, D189; SFT session 10-18): two arms on the same rows; training, checkpoint
# checks, pick, 441.
#   arms   lonr3   manifest/r3_*     speed balance cap 0.05 m per band (the balance settles at +0.025 m)
#          lonr3c  manifest/r3c15_*  cap 0.15 m (settles at +0.075 m; faster rows about 5 % heavier), all else the same
#   0. waits for logs/R3_DATA_DONE and logs/r3_go, then for every GPU runner scheduled before it to exit (the qsel tree
#      etc.), then GPUs through isfree()/gpu_pick.lock
#   1. smoke 16 draws per arm, side by side on one GPU each
#   2. training: both arms at once, 12,000 draws each on its own GPU pair, from P4b, lonB trainer settings (speed channel
#      learned, curvature held: --main-curv-off + keep both), checkpoints every 75 updates. All 4 GPUs train, so the
#      checkpoint plans (held-out on-track lonb_valdag and recovery r3_valrec; P4b's recovery plans) run as soon as an
#      arm finishes, on the GPUs it frees
#   3. summaries (lond_val_summary, r3_val_summary; both arms side by side) and r3_pick.py per arm (rules fixed before
#      the result, D187) -> eval/r3_choice_<arm>.json; each arm's top checkpoint goes on (D189: one 441 per arm)
#   4. pilot_val of each arm's pick side by side, then one 441 per arm, the arm with the larger recovery reduction first
#      (lonr3 -> eval441_dagger_lonr3, lonr3c -> eval441_dagger_lonr3c) on whichever disk has >= 185 GB; the second waits
#      <= 2 h for space, else skipped and logged. Leaderboard after each. No raw is deleted here.
# v1 (one arm, up to two 441s of that arm) was stopped while still queued behind the tree, 10-18 11:10; copy run_r3.v1.sh
# Every GPU step waits on isfree() and removes its own reservation files (gpu_res_r3_*). Log: logs/r3.out
set -u
IMG=jm-a15-b858q3-route:20260923-v1; CODE=${HOME}/jm/SFT/sft; M=${SFT_ROOT}/dagger/manifest; E=${SFT_ROOT}/dagger/eval
D=${SFT_ROOT}/dagger; LOG=$D/logs; R=$D/runs; P4B=$R/p4b/lora_final.pt; ARMS="lonr3 lonr3c"; STEPS="300 450 600 750 final"
PY=${ALPASIM_ROOT}/.venv/bin/python; OUT=$LOG/r3.out
say() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c 2>/dev/null; done | tr ',' ' '; }
reserved() { cat $LOG/gpu_res_* 2>/dev/null | tr ',' ' '; }
isfree() { local g=$1; bound | grep -qw "$g" && return 1; reserved | grep -qw "$g" && return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
take1() { local tag=$1; exec 9>$LOG/gpu_pick.lock
  while :; do flock 9
    for g in 0 1 2 3; do if isfree $g; then echo $g > $LOG/gpu_res_r3_${tag}_g$g; flock -u 9; echo $g; return; fi; done
    flock -u 9; sleep 30; done; }
take2() { local tag=$1 p a b; exec 9>$LOG/gpu_pick.lock
  while :; do flock 9
    for p in "0 1" "2 3" "0 2" "1 3" "0 3" "1 2"; do a=${p% *}; b=${p#* }
      if isfree $a && isfree $b; then echo $a > $LOG/gpu_res_r3_${tag}_g$a; echo $b > $LOG/gpu_res_r3_${tag}_g$b; flock -u 9; echo "$a $b"; return; fi; done
    flock -u 9; sleep 60; done; }
give() { rm -f $LOG/gpu_res_r3_${1}_g*; }
trap 'rm -f $LOG/gpu_res_r3_*' EXIT
man_of() { [ "$1" = lonr3 ] && echo r3 || echo r3c15; }
lora_of() { [ "$2" = final ] && echo $R/$1/lora_final.pt || echo $R/$1/lora_step$2.pt; }   # arm step

until [ -f $LOG/R3_DATA_DONE ] && [ -f $LOG/r3_go ]; do sleep 120; done
AHEAD='^bash (run_qsel_tree|run_qsel_2half|run_lonb|run_lond_train|run_lonr441|run_p0_w025|run_precheck)\.sh'
say "r3 v2 (arms $ARMS): queued behind: $(pgrep -af "$AHEAD" | awk '{print $3}' | sort -u | tr '\n' ' ')"
while pgrep -f "$AHEAD" > /dev/null; do sleep 300; done
say "r3: earlier runners done"

KEEP="--keep-weight 1.0 --keep-on all --keep-channels both --keep-accel-col keep_accel --keep-boost 5 --keep-boost-heading 15 \
  --keep-boost-speed 1.944 --keep-boost-tags turn,gt_lane_change --dagger-keep-cols --dagger-accel-off-bands H"
COMMON="--batch 8 --objective q3_fm --curv-speed-ref 5 --curv-speed-max 25 --curv-on all --lr 2e-4 --save-every 75 \
  --main-curv-off --no-accel-balance --no-dagger-accel-balance --allow-config-mismatch $KEEP"
args_of() { local m; m=$(man_of $1); echo "--init-lora $P4B --keep-ref $P4B --manifest $M/${m}_sft.parquet \
  --dagger-manifest $M/${m}_dag.parquet --dagger-labels $M/${m}_dag.labels.npz --dagger-frac 0.50"; }

# ---- 1. smoke ----
smoke() {
  local arm=$1 g; g=$(take1 smoke_$arm); rm -rf $R/${arm}_smoke
  docker run --rm --gpus device=$g --ipc=host --name $arm-smoke -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG dagger/train_dagger.py \
    $(args_of $arm) $COMMON --samples 16 --out $R/${arm}_smoke > $LOG/${arm}_smoke.log 2>&1
  give smoke_$arm
  $PY - "$R/${arm}_smoke/train.jsonl" $arm <<'PYEOF' >> $OUT 2>&1
import json, sys
L = [json.loads(l) for l in open(sys.argv[1])]
st = [d for d in L if d.get("event") == "step"]
assert any(d.get("event") == "done" for d in L), "no done event"
s0 = [d for d in L if d.get("event") == "start"][0]
assert s0.get("draws_dagger", 0) > 0 and s0.get("dagger_keep_cols"), (s0.get("draws_dagger"), s0.get("dagger_keep_cols"))
print(sys.argv[2], "smoke ok:", {k: st[-1].get(k) for k in ("loss", "loss_accel", "loss_curv", "loss_keep")}, "draws_dagger", s0.get("draws_dagger"))
PYEOF
}
smoke lonr3 & S1=$!; sleep 20; smoke lonr3c & S2=$!
wait $S1; r1=$?; wait $S2; r2=$?
if [ $r1 -ne 0 ] || [ $r2 -ne 0 ]; then say "r3: smoke FAILED (lonr3 $r1, lonr3c $r2; *_smoke.log)"; exit 1; fi
say "r3: smoke ok (both arms)"

# ---- 2. training, then checkpoint plans on the freed GPUs ----
ev() {   # tag manifest lora out
  local tag=$1 man=$2 lora=$3 out=$4 g
  [ -f $out ] && return 0
  g=$(take1 ev_$tag)
  docker run --rm --gpus device=$g --name r3-ev-$tag -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG dagger/eval_dagger.py run \
    --manifest $man --lora $lora --rank 16 --out $out > $LOG/r3_ev_$tag.log 2>&1
  give ev_$tag
}
train() {
  local arm=$1 ga gb; read ga gb < <(take2 train_$arm)
  say "$arm: train on GPUs $ga,$gb (12000 draws, from P4b, manifest/$(man_of $arm)_*)"
  docker run --rm --gpus "\"device=$ga,$gb\"" --ipc=host --name $arm-train -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} \
    -w /work/sft -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG -m torch.distributed.run \
    --nproc_per_node 2 dagger/train_dagger.py $(args_of $arm) $COMMON --samples 12000 --out $R/$arm > $LOG/${arm}_train.log 2>&1
  give train_$arm
}
evals() {   # all checkpoints of one arm, both held-out sets; each waits for a free GPU
  local arm=$1 s
  for s in $STEPS; do
    ev ${arm}_dag_$s $M/lonb_valdag.parquet $(lora_of $arm $s) $E/lond_val_${arm}_s$s.npz &
    sleep 10; ev ${arm}_rec_$s $M/r3_valrec.parquet $(lora_of $arm $s) $E/r3_val_${arm}_s$s.npz & sleep 10
  done; wait
}
ok_arm() { grep -q '"event": "done"' $R/$1/train.jsonl 2>/dev/null && [ -f $R/$1/lora_final.pt ]; }
train lonr3 & TP1=$!; sleep 60; train lonr3c & TP2=$!
sleep 120
ev p4b_rec $M/r3_valrec.parquet $P4B $E/r3_val_p4b.npz &       # waits for the first freed GPU
GOOD=""; PEND="lonr3:$TP1 lonr3c:$TP2"
while [ -n "$PEND" ]; do
  left=""
  for x in $PEND; do
    arm=${x%:*}; tp=${x#*:}
    if kill -0 $tp 2>/dev/null; then left="$left $x"; continue; fi
    if ok_arm $arm; then say "$arm: training done; checkpoint plans ($STEPS) on the freed GPUs"; GOOD="$GOOD $arm"; evals $arm &
    else say "$arm: training FAILED (${arm}_train.log)"; fi
  done
  PEND=$(echo $left); sleep 60
done
wait
GOOD=$(echo $GOOD)
[ -n "$GOOD" ] || { say "r3: no arm trained - stop"; exit 1; }
say "r3: checkpoint plans done ($GOOD)"
( cd $CODE/dagger && $PY lond_val_summary.py --manifest $M/lonb_valdag.parquet --labels $M/lonb_valdag.labels.npz \
    P4b=$E/lond_val_p4b.npz lond50=$E/lond_val_lond50.npz lonb600=$E/lond_val_lonb12_s600.npz \
    $(for a in $GOOD; do for s in $STEPS; do echo "${a}_s$s=$E/lond_val_${a}_s$s.npz"; done; done) > $LOG/r3_ontrack_summary.txt 2>&1 )
( cd $CODE/dagger && $PY r3_val_summary.py --manifest $M/r3_valrec.parquet --labels $M/r3_valrec.labels.npz \
    P4b=$E/r3_val_p4b.npz $(for a in $GOOD; do for s in $STEPS; do echo "${a}_s$s=$E/r3_val_${a}_s$s.npz"; done; done) > $LOG/r3_recovery_summary.txt 2>&1 )
say "r3: summaries -> $LOG/r3_ontrack_summary.txt, $LOG/r3_recovery_summary.txt"

# ---- 3. pick per arm ----
for a in $GOOD; do
  ( cd $CODE/dagger && $PY r3_pick.py --valdag $M/lonb_valdag.parquet --valdag-labels $M/lonb_valdag.labels.npz \
      --valrec $M/r3_valrec.parquet --valrec-labels $M/r3_valrec.labels.npz --p4b-dag $E/lond_val_p4b.npz \
      --p4b-rec $E/r3_val_p4b.npz --eval-dir $E --runs-dir $R --arm $a --out r3_choice_$a.json $STEPS > $LOG/r3_pick_$a.log 2>&1 ) \
    || say "$a: pick FAILED (r3_pick_$a.log)"
done
ORDER=$($PY - $E $GOOD <<'PYEOF'
import json, sys
from pathlib import Path
E, rows = Path(sys.argv[1]), []
for a in sys.argv[2:]:
    f = E / f"r3_choice_{a}.json"
    if f.exists():
        d = json.loads(f.read_text())
        if d["runs"]:
            s = d["runs"][0]["step"]; rows.append((d["recovery_reduction_m"][s], a, s))
print(" ".join(f"{a}:{s}" for _, a, s in sorted(rows, reverse=True)))
PYEOF
)
say "r3: picks (larger recovery reduction first): ${ORDER:-none} ($E/r3_choice_<arm>.json)"
[ -n "$ORDER" ] || { say "r3: no checkpoint satisfies the two-sided condition - no 441"; say "R3_DONE"; exit 0; }

# ---- 4. pilot_val + 441 ----
pv() {
  local a=$1 s=$2 g; g=$(take1 pv_$a)
  docker run --rm --gpus device=$g --name r3-pv-$a -v $CODE:/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python $IMG eval_openloop.py \
    --manifest ${SFT_ROOT}/manifest.parquet --subset pilot_val --lora $(lora_of $a $s) --rank 16 --out $E/${a}_pilotval.parquet > $LOG/${a}_pilot.log 2>&1
  give pv_$a
}
for x in $ORDER; do pv ${x%:*} ${x#*:} & sleep 20; done; wait
say "r3: pilot_val done"
i=0
for x in $ORDER; do
  a=${x%:*}; s=${x#*:}; i=$((i + 1)); LORA=$(lora_of $a $s)
  O441=""; waited=0
  while :; do
    if [ "$(df --output=avail -B1G ${DATA_ROOT} | tail -1 | tr -d ' ')" -ge 185 ]; then O441=${SFT_ROOT}/eval441_dagger_$a; break; fi
    if [ "$(df --output=avail -B1G ${HOME}/sft_ssd | tail -1 | tr -d ' ')" -ge 185 ]; then O441=${HOME}/sft_ssd/eval441_dagger_$a; break; fi
    if [ $i -ge 2 ] && [ $waited -ge 7200 ]; then break; fi
    sleep 300; waited=$((waited + 300))
  done
  if [ -z "$O441" ]; then say "$a: 441 SKIPPED - no disk space after 2 h (step $s; run it later by hand)"; continue; fi
  say "$a: 441 of step $s -> $O441 ($LORA)"
  ( cd $D && bash run_cl_test40.sh 441 ${a}441 $LORA $((56000 + 2000 * (i - 1))) $O441 0,1,2,3 180 >> $OUT 2>&1 )
  ( cd $CODE && flock $LOG/r2_table.lock nice -n 19 $PY leaderboard.py > ${SFT_ROOT}/pipeline/leaderboard_run.log 2>&1 ) && say "$a: LEADERBOARD.md rebuilt"
  say "$a: 441 done"
done
say "R3_DONE"

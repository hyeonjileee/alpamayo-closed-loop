#!/bin/bash
# lonD collection (D158, D159, D161; SFT session 10-15; DAGGER.md 15): P4b drives the 902 training scenes where WK fell
# behind (scenes/lond_902.txt), with the submission settings (N=16, Q3, harmonizer off), and every batch is turned into
# lonD data on CPU while the next batch drives:
#   lond_states.py (on-track fresh plans, plan deficit d, human label) -> pack.py (frames of those moments)
#   -> coc_from_rollout.py (the driver's own CoC per tick) -> nav_conflict.py (route-prompt conflicts, D91) -> PACKED
# Queue: waits until every GPU runner scheduled before it has exited (the other
# session's run_qsel.sh, this session's run_lonN.sh and run_lon_valev.sh, a harmonizer 441), then holds GPUs 0-3 through
# isfree() (no gpu_res_* entry, no container bound, < 2 GB used) and releases them itself (trap).
# Raw rollouts stay (keep them for analysis; ${DATA_ROOT} had 902 GB free). Nothing is deleted or moved.
#   batches   144 scenes (3 rounds of 4 slots x 12) -> 7 batches, ~1.3 h each (round 1: ~100 scenes / h)
#   stop      touch ${SFT_ROOT}/dagger/logs/LOND_PAUSE: no new batch starts (the running one finishes)
#   end       LOND_COLLECT_DONE (GPUs released), LOND_DATA_DONE (every batch PACKED)
# Usage: setsid nohup bash run_lond_collect.sh > /dev/null 2>&1 < /dev/null &    log: ${SFT_ROOT}/dagger/logs/lond.out
set -u
TAG=dagger_p4b; LORA=${SFT_ROOT}/dagger/runs/p4b/lora_final.pt; PORT=42000   # 36000s clash with VS Code (36831)
SFT=${HOME}/jm/SFT; DG=$SFT/sft/dagger; D=${SFT_ROOT}/dagger; LOG=$D/logs; OUT=$LOG/lond.out
SCENES=$SFT/scenes/lond_902.txt; OB=${SFT_ROOT}/lond_p4b; BATCH=144; NEED_GB=80
PY=${ALPASIM_ROOT}/.venv/bin/python; CPU="taskset -c 32-47 nice -n 19 $PY -I"
ST=$D/lond/states; NV=$D/lond/nav; P=$D/packs/lond; C=$D/coc/lond; B=$D/lond/batches
say() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
mkdir -p $OB $ST $NV $P $C $B
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c 2>/dev/null; done | tr ',' ' '; }
reserved() { cat $LOG/gpu_res_* 2>/dev/null | tr ',' ' '; }
isfree() { local g=$1; bound | grep -qw "$g" && return 1; reserved | grep -qw "$g" && return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
free_gb() { df --output=avail -B1G "$1" | tail -1 | tr -d ' '; }
trap 'rm -f $LOG/gpu_res_lond_g*' EXIT

# 0. image = the P4b submission-set image already used for P4b 441 (LoRA merged at load); its LoRA hash must be P4b's
SHA=$(sha256sum $LORA | cut -d' ' -f1); got=$(grep "lora.pt" $SFT/deploy/build-$TAG.sha256 | cut -d' ' -f1)
[ "$SHA" = "$got" ] || { say "lond: LoRA hash mismatch $SHA vs $got"; exit 1; }
{ echo "tag $TAG lora $LORA sha $SHA port $PORT out $OB batch $BATCH"; sha256sum $DG/lond_states.py $DG/pack.py \
    $DG/coc_from_rollout.py $DG/nav_conflict.py $DG/build_lond_manifest.py $0; date '+%m-%d %H:%M start'; } > $D/code_sha256_lond.txt

# 1. back of the queue: every runner scheduled before this one must have exited
AHEAD='^bash (run_qsel|run_lon[0-9]+|run_lon_valev|run_441_harmon)\.sh'
say "lond: queued behind: $(pgrep -af "$AHEAD" | awk '{print $3}' | sort -u | tr '\n' ' ')"
while pgrep -f "$AHEAD" > /dev/null; do sleep 300; done
say "lond: every earlier GPU runner has exited; waiting for GPUs 0-3"

# 2. batches (lond_902.txt order) and hold all four GPUs
split -d -a 2 -l $BATCH $SCENES $B/b
NB=$(ls $B/b?? | wc -l)
exec 9>$LOG/gpu_pick.lock
held=""
while [ "$(echo $held | wc -w)" -lt 4 ]; do
  flock 9
  for g in 0 1 2 3; do
    echo " $held " | grep -q " $g " && continue
    if isfree $g; then held="$held $g"; echo $g > $LOG/gpu_res_lond_g$g; fi
  done
  flock -u 9
  [ "$(echo $held | wc -w)" -lt 4 ] && sleep 30
done
say "lond: GPUs 0-3 held; $NB batches of $BATCH scenes -> $OB"

check_chunks() {   # every finished chunk ran P4b's LoRA with N = 16 (on-policy)
  $PY -I - "$SHA" "$@" <<'PYEOF'
import glob, json, sys
sha, roots = sys.argv[1], sys.argv[2:]
bad, n = [], 0
for root in roots:
    for a in sorted(glob.glob(f"{root}/c*/driver/b858-q3-audit.jsonl")):
        got_sha = ticks = None
        for line in open(a):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("event") == "sft_lora_merged":
                got_sha = r.get("lora_sha256")
            if r.get("event") == "model_loaded":
                ticks = r.get("fixed_temporal_cache_ticks")
            if got_sha and ticks is not None:
                break
        n += 1
        if got_sha != sha or ticks != 16:
            bad.append((a, got_sha, ticks))
print(f"{n} chunks checked, {len(bad)} off-policy", bad[:3])
sys.exit(1 if bad or n == 0 else 0)
PYEOF
}

post() {   # batch index, batch dir: lonD data from this batch's rollouts (CPU, 16 cores at nice 19)
  local k=$1 R=$2
  {
    cd $DG; echo "$(date '+%m-%d %H:%M') post b$k start"
    $CPU $DG/lond_states.py --roots $R ${R}_rerun --round lond --out $ST/lond_b$k.parquet --workers 10 || return 1
    while [ "$(free_gb $P)" -lt 20 ]; do sleep 120; done
    $CPU $DG/pack.py --states $ST/lond_b$k.parquet --out $P --selected-only --workers 10 || return 1
    $CPU $DG/coc_from_rollout.py --roots $R ${R}_rerun --out $C/b$k || return 1
    $CPU $DG/nav_conflict.py --labels $ST/lond_b$k.parquet --coc $C/b$k --out $NV/nav_b$k.parquet --workers 6 || return 1
    touch $R/PACKED
    echo "$(date '+%m-%d %H:%M') post b$k PACKED"
  } >> $LOG/lond_post_b$k.log 2>&1
}

POSTS=""
for f in $B/b??; do
  k=${f##*/b}; R=$OB/b$k
  if [ -f $R/PACKED ]; then say "lond: b$k already packed"; continue; fi
  while [ -f $LOG/LOND_PAUSE ] || [ "$(free_gb $OB)" -lt $NEED_GB ]; do
    [ -z "${waited:-}" ] && say "lond: b$k waits (pause file or < $NEED_GB GB free on $OB: $(free_gb $OB) GB)"
    waited=1; sleep 120
  done
  unset waited
  say "lond: b$k ($(wc -l < $f) scenes) on GPUs 0-3 -> $R"
  cd $SFT/collect
  $PY orchestrate.py --mode closedloop --harmonizer off --scene-list $SCENES --scene-file $f --slots "0:0,1:1,2:2,3:3" \
      --chunk-size 12 --driver-image jm-a15-b858q3-sft:$TAG --port-base $PORT --driver-port-base $((PORT + 1000)) \
      --out-root $R >> $LOG/lond_b${k}_orch.log 2>&1 &
  OP=$!
  sleep 20
  $PY -c "import sys; import prefetch; sys.argv = ['prefetch.py', '--out-root', '$R']; sys.exit(prefetch.main())" >> $LOG/lond_b${k}_prefetch.log 2>&1 &
  PP=$!
  wait $OP; kill $PP 2>/dev/null
  cd $SFT/sft
  $PY -I -c "
import sys; sys.path.insert(0, '$SFT/sft')
from pathlib import Path
import report_sft441 as rep
bad = [x for x, r in rep.results([Path('$R')]).items() if rep.is_infra(r)]
Path('$LOG/lond_b${k}_infra.txt').write_text('\n'.join(bad) + ('\n' if bad else ''))
print(len(bad), 'infra failures')
" >> $LOG/lond_b${k}_orch.log 2>&1
  if [ -s $LOG/lond_b${k}_infra.txt ]; then
    say "lond: b$k rerunning $(wc -l < $LOG/lond_b${k}_infra.txt) infra failures"
    cd $SFT/collect && $PY orchestrate.py --mode closedloop --harmonizer off --scene-list $SCENES \
        --scene-file $LOG/lond_b${k}_infra.txt --slots "1:0,3:2" --chunk-size 3 --driver-image jm-a15-b858q3-sft:$TAG \
        --port-base $((PORT + 500)) --driver-port-base $((PORT + 1500)) --out-root ${R}_rerun >> $LOG/lond_b${k}_orch.log 2>&1
  fi
  if ! check_chunks $R ${R}_rerun >> $LOG/lond_b${k}_orch.log 2>&1; then
    say "lond: b$k OFF-POLICY chunk (LoRA sha / N) -> stopping, see $LOG/lond_b${k}_orch.log"
    exit 1
  fi
  say "lond: b$k driven, on-policy check ok; data in the background"
  ( post $k $R || echo "$(date '+%m-%d %H:%M') lond: post b$k FAILED, see $LOG/lond_post_b$k.log" >> $OUT ) &
  POSTS="$POSTS $!"
done
rm -f $LOG/gpu_res_lond_g*
say "LOND_COLLECT_DONE (GPUs released)"
wait $POSTS
say "LOND_DATA_DONE ($(ls $OB/b??/PACKED 2>/dev/null | wc -l) / $NB batches packed)"

#!/bin/bash
# [v1b restart copy, 10-22 21:5x: b01's split chunks c0000a/b had no guard log (copier regex) -> false OFF-POLICY stop at 20:04;
#  fixes: copier accepts c[0-9]+[a-z]*, a chunk without a guard log passes if its chunk-manifest shows the v1 image digest, batches
#  with PACKED are skipped, a batch with DRIVEN is not driven again (check + data only), NEED_GB 35]
# Guard-in-the-loop lateral DAgger collection (qsel 10-22, D255):
# LON-D50 + hybrid nav + route guard v1 (image jm-a15-b858q3-sft:hyb_lond50_gon, the one the guard 441 test ran) drives the 370
# training scenes where LON-D50's own collection had lateral recovery states (gcol_370.txt, rlat_d50; no overlap with the 441),
# in 5 batches of 74. Copy of dagger/run_d50_collect.sh (SFT session, untouched) with: that image, those scenes, batch dirs
# gv1bXX (unique container names), port 48000, the guard log copier (copy_gcol_logs.sh: run_chunk.py does not copy
# route-guard.jsonl), the on-policy check also requires the guard config line (mode on, v1), and packing with the qsel copy of
# pack.py whose nav replay is the HYBRID route_nav (gdagger/code; replay = driver audit 38/38 on three guard-on rollouts).
# Per batch on CPU while the next drives: lond_states.py -> pack.py (copy) -> coc_from_rollout.py -> nav_conflict.py -> PACKED.
# Queue: after the guard 441 test (guard_gon / guard_gsh G_DONE), then GPUs 0-3 through isfree(); releases them itself.
# Disk: a batch (~29 GB raw) goes to ${SFT_ROOT}/gcol_v1 if >= 40 GB free, else ${HOME}/sft_ssd/gcol_v1, else waits.
# Nothing is deleted.  stop: touch logs/GCOL_PAUSE (no new batch).  end: logs/GCOL_COLLECT_DONE, logs/GCOL_DATA_DONE
#   setsid nohup bash run_gcol_v1.sh > /dev/null 2>&1 < /dev/null &      log: logs/gcol.out
set -u
TAG=hyb_lond50_gon; LORA=${SFT_ROOT}/dagger/runs/lond50/lora_final.pt; PORT=48000
SFT=${HOME}/jm/SFT; DG=$SFT/sft/dagger; D=${SFT_ROOT}/dagger; LOG=$D/logs; G=${SFT_ROOT}/analysis/qsel/gdagger; OUT=$G/logs/gcol.out
SCENES=$G/gcol_370.txt; OB=${SFT_ROOT}/gcol_v1; OB2=${HOME}/sft_ssd/gcol_v1; BATCH=74; NEED_GB=35; DIGEST=sha256:03d76ae10e111ca9381f3c823051f66925f5eabaa905b3baaa1400bc460a151b
PY=${ALPASIM_ROOT}/.venv/bin/python; CPU="taskset -c 32-47 nice -n 19 $PY -I"
ST=$D/gcol_v1/states; NV=$D/gcol_v1/nav; P=$D/packs/gcol_v1; C=$D/coc/gcol_v1; B=$D/gcol_v1/batches
say() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
mkdir -p $OB $OB2 $ST $NV $P $C $B $G/logs
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c 2>/dev/null; done | tr ',' ' '; }
reserved() { cat $LOG/gpu_res_* 2>/dev/null | tr ',' ' '; }
isfree() { local g=$1; bound | grep -qw "$g" && return 1; reserved | grep -qw "$g" && return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
free_gb() { df --output=avail -B1G "$1" | tail -1 | tr -d ' '; }
trap 'rm -f $LOG/gpu_res_gcol_g*; [ -f $G/logs/GCOL_COLLECT_DONE ] || touch $G/logs/GCOL_STOPPED' EXIT

SHA=$(sha256sum $LORA | cut -d' ' -f1); got=$(grep "lora.pt" ${SFT_ROOT}/analysis/qsel/route_guard/deploy_guard/build-$TAG.sha256 | cut -d' ' -f1)
[ "$SHA" = "$got" ] || { say "gcol: LoRA hash mismatch $SHA vs $got"; exit 1; }
{ echo "tag $TAG lora $LORA sha $SHA port $PORT out $OB batch $BATCH"; sha256sum $DG/lond_states.py $G/code/pack.py $G/code/pack_scenes.py \
    $DG/coc_from_rollout.py $DG/nav_conflict.py $0; date '+%m-%d %H:%M start'; } > $G/code_sha256_gcol.txt

say "gcol: queued behind the guard 441 test (guard_gon / guard_gsh)"
until grep -q G_DONE ${SFT_ROOT}/analysis/qsel/route_guard/logs/guard_gon.out 2>/dev/null && grep -q G_DONE ${SFT_ROOT}/analysis/qsel/route_guard/logs/guard_gsh.out 2>/dev/null; do sleep 30; done
say "gcol: guard 441 test done; waiting for GPUs 0-3"
[ -f $B/b00 ] || split -d -a 2 -l $BATCH $SCENES $B/b
NB=$(ls $B/b?? | wc -l)
exec 9>$LOG/gpu_pick.lock
held=""
while [ "$(echo $held | wc -w)" -lt 4 ]; do
  flock 9
  for g in 0 1 2 3; do echo " $held " | grep -q " $g " && continue
    if isfree $g; then held="$held $g"; echo $g > $LOG/gpu_res_gcol_g$g; fi; done
  flock -u 9
  [ "$(echo $held | wc -w)" -lt 4 ] && sleep 30
done
say "gcol: GPUs 0-3 held; $NB batches of $BATCH scenes"
setsid nohup bash $G/copy_gcol_logs.sh > $G/logs/copy_gcol.err 2>&1 < /dev/null &

check_chunks() {   # LON-D50's LoRA, N = 16, and the guard ran as v1 (mode on, REACH 0, ESC 0)
  $PY -I - "$SHA" "$DIGEST" "$@" <<'PYEOF'
import glob, json, sys
sha, digest, roots = sys.argv[1], sys.argv[2], sys.argv[3:]
nolog = []
bad, n = [], 0
for root in roots:
    for a in sorted(glob.glob(f"{root}/c*/driver/b858-q3-audit.jsonl")):
        got_sha = ticks = None
        for line in open(a):
            try: r = json.loads(line)
            except ValueError: continue
            if r.get("event") == "sft_lora_merged": got_sha = r.get("lora_sha256")
            if r.get("event") == "model_loaded": ticks = r.get("fixed_temporal_cache_ticks")
            if got_sha and ticks is not None: break
        g = a.replace("b858-q3-audit.jsonl", "route-guard.jsonl"); cfg = None
        try:
            for line in open(g):
                r = json.loads(line)
                if r.get("event") == "route_guard_config": cfg = r; break
        except OSError: pass
        n += 1
        if cfg is None:   # guard log not copied: the chunk manifest must show the v1 image itself
            try: drv = json.load(open(a.replace("driver/b858-q3-audit.jsonl", "chunk-manifest.json"))).get("driver") or {}
            except (OSError, ValueError): drv = {}
            if drv.get("image") == "jm-a15-b858q3-sft:hyb_lond50_gon" and drv.get("digest") == digest:
                nolog.append(a); cfg = {"mode": "on"}
        if got_sha != sha or ticks != 16 or not cfg or cfg.get("mode") != "on" or cfg.get("REACH", 0) or cfg.get("ESC", 0):
            bad.append((a, got_sha, ticks, cfg))
print(f"{n} chunks checked, {len(bad)} off-policy", bad[:3], f"; {len(nolog)} on the v1 image but without a guard log (rows dropped from the data):", nolog)
sys.exit(1 if bad or n == 0 else 0)
PYEOF
}

post() {   # batch index, batch dir
  local k=$1 R=$2
  {
    cd $DG; echo "$(date '+%m-%d %H:%M') post b$k start"
    $CPU $DG/lond_states.py --roots $R ${R}_rerun --round gcolv1 --out $ST/gcol_b$k.parquet --workers 10 || return 1
    while [ "$(free_gb $P)" -lt 20 ]; do sleep 120; done
    $CPU $G/code/pack.py --states $ST/gcol_b$k.parquet --out $P --selected-only --workers 10 || return 1
    $CPU $DG/coc_from_rollout.py --roots $R ${R}_rerun --out $C/b$k || return 1
    $CPU $DG/nav_conflict.py --labels $ST/gcol_b$k.parquet --coc $C/b$k --out $NV/nav_b$k.parquet --workers 6 || return 1
    touch $R/PACKED
    echo "$(date '+%m-%d %H:%M') post b$k PACKED"
  } >> $G/logs/gcol_post_b$k.log 2>&1
}

POSTS=""
for f in $B/b??; do
  k=${f##*/b}
  if [ -f $OB/gv1b$k/PACKED ] || [ -f $OB2/gv1b$k/PACKED ]; then say "gcol: b$k already packed - skipped"; continue; fi
  R=""; [ -f $OB/gv1b$k/DRIVEN ] && R=$OB/gv1b$k; [ -f $OB2/gv1b$k/DRIVEN ] && R=$OB2/gv1b$k
  if [ -n "$R" ]; then say "gcol: b$k already driven ($R) - check + data only"
  else
  while :; do
    if [ ! -f $G/logs/GCOL_PAUSE ]; then
      if [ "$(free_gb $OB)" -ge $NEED_GB ]; then R=$OB/gv1b$k; break; fi
      if [ "$(free_gb $OB2)" -ge $NEED_GB ]; then R=$OB2/gv1b$k; break; fi
    fi
    [ -z "${waited:-}" ] && say "gcol: b$k waits (pause file, or < $NEED_GB GB free: $(free_gb $OB) / $(free_gb $OB2) GB)"
    waited=1; sleep 120
  done
  unset waited
  say "gcol: b$k ($(wc -l < $f) scenes) on GPUs 0-3 -> $R"
  cd $SFT/collect
  $PY orchestrate.py --mode closedloop --harmonizer off --scene-list $SCENES --scene-file $f --slots "0:0,1:1,2:2,3:3" \
      --chunk-size 12 --driver-image jm-a15-b858q3-sft:$TAG --port-base $PORT --driver-port-base $((PORT + 1000)) \
      --out-root $R >> $G/logs/gcol_b${k}_orch.log 2>&1 &
  OP=$!
  sleep 20
  $PY -c "import sys; import prefetch; sys.argv = ['prefetch.py', '--out-root', '$R']; sys.exit(prefetch.main())" >> $G/logs/gcol_b${k}_prefetch.log 2>&1 &
  PP=$!
  wait $OP; kill $PP 2>/dev/null
  cd $SFT/sft
  $PY -I -c "
import sys; sys.path.insert(0, '$SFT/sft')
from pathlib import Path
import report_sft441 as rep
bad = [x for x, r in rep.results([Path('$R')]).items() if rep.is_infra(r)]
Path('$G/logs/gcol_b${k}_infra.txt').write_text('\n'.join(bad) + ('\n' if bad else ''))
print(len(bad), 'infra failures')
" >> $G/logs/gcol_b${k}_orch.log 2>&1
  if [ -s $G/logs/gcol_b${k}_infra.txt ]; then
    say "gcol: b$k rerunning $(wc -l < $G/logs/gcol_b${k}_infra.txt) infra failures"
    cd $SFT/collect && $PY orchestrate.py --mode closedloop --harmonizer off --scene-list $SCENES \
        --scene-file $G/logs/gcol_b${k}_infra.txt --slots "1:0,3:2" --chunk-size 3 --driver-image jm-a15-b858q3-sft:$TAG \
        --port-base $((PORT + 500)) --driver-port-base $((PORT + 1500)) --out-root ${R}_rerun >> $G/logs/gcol_b${k}_orch.log 2>&1
  fi
  touch $R/DRIVEN
  fi
  sleep 10   # let the log copier take the last lines of the rerun drivers
  if ! check_chunks $R ${R}_rerun >> $G/logs/gcol_b${k}_orch.log 2>&1; then
    say "gcol: b$k OFF-POLICY chunk (LoRA sha / N / guard config) -> stopping, see logs/gcol_b${k}_orch.log"; exit 1
  fi
  say "gcol: b$k driven, on-policy check ok; data in the background"
  post $k $R &
  POSTS="$POSTS $!"
done
rm -f $LOG/gpu_res_gcol_g*
touch $G/logs/GCOL_COLLECT_DONE
say "GCOL_COLLECT_DONE (GPUs released)"
fail=0; for p in $POSTS; do wait $p || fail=1; done
n=$(ls $OB/gv1b*/PACKED $OB2/gv1b*/PACKED 2>/dev/null | wc -l)
[ $fail = 0 ] && { touch $G/logs/GCOL_DATA_DONE; say "GCOL_DATA_DONE ($n / $NB batches packed)"; } || say "gcol: some batch data FAILED (logs/gcol_post_b*.log)"

#!/bin/bash
# route-guard.jsonl out of the collection's driver containers (run_chunk.py copies only the B858 files) into
# <batch dir>/<chunk>/driver/ every 5 s (.part then mv, never shrinks). Stops at logs/GCOL_COLLECT_DONE or GCOL_STOPPED.
OB=${SFT_ROOT}/gcol_v1; OB2=${HOME}/sft_ssd/gcol_v1; L=${SFT_ROOT}/analysis/qsel/gdagger/logs
while true; do
  for c in $(docker ps --format '{{.Names}}' | grep -E '^sft-closedloop-gv1b[0-9]+(-rerun)?-c[0-9]+[a-z]*-driver$'); do
    b=$(echo $c | sed -E 's/^sft-closedloop-(gv1b[0-9]+)(-rerun)?-(c[0-9]+[a-z]*)-driver$/\1/')
    rr=$(echo $c | sed -E 's/^sft-closedloop-(gv1b[0-9]+)(-rerun)?-(c[0-9]+[a-z]*)-driver$/\2/' | tr '-' '_')
    ch=$(echo $c | sed -E 's/^sft-closedloop-(gv1b[0-9]+)(-rerun)?-(c[0-9]+[a-z]*)-driver$/\3/')
    for base in $OB $OB2; do [ -d $base/${b}${rr}/$ch ] && { d=$base/${b}${rr}/$ch/driver; break; }; d=""; done
    [ -z "$d" ] && continue
    mkdir -p $d
    if docker exec $c cat /tmp/jm-w8-driver/route-guard.jsonl > $d/.route-guard.part 2>/dev/null; then
      new=$(wc -l < $d/.route-guard.part); old=$(cat $d/route-guard.jsonl 2>/dev/null | wc -l)
      [ "$new" -ge "$old" ] && mv $d/.route-guard.part $d/route-guard.jsonl || rm -f $d/.route-guard.part
    else rm -f $d/.route-guard.part; fi
  done
  [ -f $L/GCOL_COLLECT_DONE ] || [ -f $L/GCOL_STOPPED ] && break
  sleep 5
done

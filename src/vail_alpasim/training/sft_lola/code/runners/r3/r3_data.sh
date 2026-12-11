#!/bin/bash
# R3 data (D186, D187; SFT session 10-18): after labels.py (planner labels at the P4b collection's off-track moments)
# -> pack.py (frames of the labelled moments, into packs/r3: a separate folder, pack.py replaces a session's pack)
# -> nav_conflict.py per collection batch (its CoC folder) -> build_r3_manifest.py. CPU only, cores 32-47, nice 19.
# End marker: ${SFT_ROOT}/dagger/logs/R3_DATA_DONE. Log: ${SFT_ROOT}/dagger/r3/r3_data.log
set -u
SFT=${HOME}/jm/SFT; DG=$SFT/sft/dagger; D=${SFT_ROOT}/dagger; R3=$D/r3; LOG=$D/logs; M=$D/manifest
PY=${ALPASIM_ROOT}/.venv/bin/python; CPU="taskset -c 32-47 nice -n 19 $PY -I"
say() { echo "$(date '+%m-%d %H:%M') $*" >> $R3/r3_data.log; }
until grep -q "^states .*labelled" $R3/labels_r3.log 2>/dev/null; do sleep 60; done
say "labels done: $(grep '^states' $R3/labels_r3.log)"
cd $DG
$PY -I - <<'PYEOF' || { say "ok-table FAILED"; exit 1; }
import pandas as pd
L = pd.read_parquet("${SFT_ROOT}/dagger/r3/labels_r3.parquet")
k = L[L.ok.astype(bool)].copy(); k["selected"] = True
k.to_parquet("${SFT_ROOT}/dagger/r3/labels_r3_ok.parquet")
print("ok rows", len(k), "sessions", k.session_uuid.nunique())
PYEOF
say "pack -> $D/packs/r3"
$CPU $DG/pack.py --states $R3/labels_r3_ok.parquet --out $D/packs/r3 --selected-only --workers 10 >> $R3/pack.log 2>&1 || { say "pack FAILED"; exit 1; }
say "pack done: $(tail -1 $R3/pack.log)"
for k in 00 01 02 03 04 05 06; do
  $PY -I - $k <<'PYEOF' || { say "nav split FAILED b$k"; exit 1; }
import sys, pandas as pd
k = sys.argv[1]
L = pd.read_parquet("${SFT_ROOT}/dagger/r3/labels_r3_ok.parquet")
b = L[L.asl.str.contains(f"/lond_p4b/b{k}/") | L.asl.str.contains(f"/lond_p4b/b{k}_rerun/")]
b.to_parquet(f"${SFT_ROOT}/dagger/r3/labels_r3_b{k}.parquet"); print(k, len(b))
PYEOF
  $CPU $DG/nav_conflict.py --labels $R3/labels_r3_b$k.parquet --coc $D/coc/lond/b$k --out $R3/nav_b$k.parquet --workers 6 >> $R3/nav.log 2>&1 \
    || { say "nav FAILED b$k"; exit 1; }
done
say "nav done: $(grep -c . $R3/nav.log) log lines"
$CPU $DG/build_r3_manifest.py --labels $R3/labels_r3.parquet --states $R3/states_r3.parquet --nav "$R3/nav_b*.parquet" \
  --coc $D/coc/lond/b* --packs $D/packs/r3 --lonb-dag $M/lonb_dag.parquet --lonb-labels $M/lonb_dag.labels.npz \
  --lonb-sft $M/lonb_sft.parquet --out $M/r3 > $R3/manifest.log 2>&1 || { say "manifest FAILED (manifest.log)"; exit 1; }
say "manifest built: $M/r3.json"
touch $LOG/R3_DATA_DONE
say "R3_DATA_DONE"

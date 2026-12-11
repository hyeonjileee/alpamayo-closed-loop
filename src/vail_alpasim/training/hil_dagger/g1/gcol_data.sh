#!/bin/bash
# G1 lateral DAgger data from the guard-on collection (D255, D257; qsel 10-22). Same steps as dagger/rlat/rlat_coll_data.sh
# + r5_plan/build_lean.sh + run_r5.sh steps 1-2, then the guard steps:
#   select (rlat rule: |d| >= 0.5 m or |psi| >= 5 deg, |d| <= 3.5, |lag| <= 15, not a failed run's tail; PLUS fresh plans the
#   v1 guard changed) -> labels.py (r5_plan/code: planner call fixed for AlpaSim #215, D250) -> pack (gdagger/code: hybrid nav)
#   -> nav_conflict per batch -> lat_plan_c (c3 vs the EXECUTED = after-guard plan) -> build_lat_manifest (G1 rows + SFT rows
#   sft_no_test40, as R4-C) -> cap_push 1.0 m (from the executed plan) -> cell_balance 9 cells -> gweights (fire / onset x1.5
#   unless the route is > 1 m off the human path, scene cap) -> b_residual (target = label' - the guard's shift at t0, D257).
# Waits for logs/GCOL_DATA_DONE. CPU only, cores 32-47, nice 19. End: logs/G1_DATA_DONE. Log: logs/gcol_data.log
set -u
G=${SFT_ROOT}/analysis/qsel/gdagger; DG=${SFT_ROOT}/analysis/qsel/r5_plan/code; D=${SFT_ROOT}/dagger; O=$D/rlat_gcol; GM=$G/manifest
PY=${ALPASIM_ROOT}/.venv/bin/python; CPU="taskset -c 32-47 nice -n 19 $PY -I"; LOG=$G/logs/gcol_data.log; R5=${SFT_ROOT}/analysis/qsel/r5_plan
say() { echo "$(date '+%m-%d %H:%M') $*" >> $LOG; }
mkdir -p $O $GM
say "waiting for GCOL_DATA_DONE"
until [ -f $G/logs/GCOL_DATA_DONE ]; do [ -f $G/logs/GCOL_STOPPED ] && { say "collection stopped without GCOL_DATA_DONE - nothing built"; exit 1; }; sleep 120; done
say "selecting"
$PY -I - $D/gcol_v1/states $O <<'PYEOF' >> $LOG 2>&1 || { say "select FAILED"; exit 1; }
import glob, json, sys, zlib, numpy as np, pandas as pd
from pathlib import Path
st, out = sys.argv[1:3]
S = pd.concat([pd.read_parquet(f).drop(columns=["future_xyz", "future_rot", "loss_mask", "ok", "n_valid", "lab_v05", "lab_lat_end"], errors="ignore")
               for f in sorted(glob.glob(f"{st}/gcol_b*.parquet"))], ignore_index=True)
fired = set()
for f in glob.glob("${SFT_ROOT}/gcol_v1/gv1b*/c*/driver/route-guard.jsonl") + glob.glob("${HOME}/sft_ssd/gcol_v1/gv1b*/c*/driver/route-guard.jsonl"):
    for l in open(f):
        d = json.loads(l)
        if d.get("event") == "guard" and d.get("fire"): fired.add((d["session_uuid"], int(d["t"])))
logged = {str(Path(f).parents[1]) for f in glob.glob("${SFT_ROOT}/gcol_v1/gv1b*/c*/driver/route-guard.jsonl") + glob.glob("${HOME}/sft_ssd/gcol_v1/gv1b*/c*/driver/route-guard.jsonl")}
n0 = len(S); S = S[S.run_dir.astype(str).str.rstrip("/").isin(logged)].reset_index(drop=True)
print(f"dropped {n0 - len(S)} fresh plans from chunks without a guard log (10-22 b01 c0000a/b: copier missed split chunks)")
psi = np.degrees(S.psi.abs()); fire = np.array([(s, int(t)) in fired for s, t in zip(S.session_uuid, S.t0_us)])
base = (S.d.abs() <= 3.5) & (S.lag.abs() <= 15.0) & ~S.run_failed.fillna(False).astype(bool)
m = base & (((S.d.abs() >= 0.5) | (psi >= 5.0)) | fire)
L = S[m].copy(); L["kind"] = "lateral"; L["selected"] = True
L["val"] = L.scene_id.map(lambda s: zlib.crc32(s.encode()) % 10 == 0)
L["moment_id"] = "rlat_gcol|" + L.scene_id + "|" + L.t0_us.astype(str)
L.to_parquet(f"{out}/states_lat_gcol.parquet")
print(f"fresh plans {len(S)} in {S.scene_id.nunique()} scenes; guard-changed fresh plans {int(fire.sum())}; selected {len(L)} "
      f"(rlat rule {int((base & ((S.d.abs() >= 0.5) | (psi >= 5.0))).sum())}, guard-only {int((base & fire & ~((S.d.abs() >= 0.5) | (psi >= 5.0))).sum())}) in {L.scene_id.nunique()} scenes, val {int(L.val.sum())}")
PYEOF
say "labels start"
cd $DG && $CPU $DG/labels.py --states $O/states_lat_gcol.parquet --out $O/labels_lat_gcol.parquet --workers 12 > $O/labels_lat_gcol.log 2>&1 || { say "labels FAILED"; exit 1; }
say "labels done: $(grep '^states' $O/labels_lat_gcol.log | cut -c1-200)"
$PY -I - $O <<'PYEOF' >> $LOG 2>&1 || { say "ok-table FAILED"; exit 1; }
import sys, pandas as pd
o = sys.argv[1]; L = pd.read_parquet(f"{o}/labels_lat_gcol.parquet"); k = L[L.ok.astype(bool)].copy(); k["selected"] = True
k.to_parquet(f"{o}/labels_lat_gcol_ok.parquet"); print("ok rows", len(k), "sessions", k.session_uuid.nunique(), "scenes", k.scene_id.nunique())
PYEOF
say "pack -> $D/packs/rlat_gcol (hybrid nav copy)"
$CPU $G/code/pack.py --states $O/labels_lat_gcol_ok.parquet --out $D/packs/rlat_gcol --selected-only --workers 10 >> $O/pack.log 2>&1 || { say "pack FAILED"; exit 1; }
say "pack done: $(tail -1 $O/pack.log | cut -c1-150)"
for k in 00 01 02 03 04 05 06 07; do
  $PY -I - $O $k <<'PYEOF' >> $LOG 2>&1
import sys, pandas as pd
o, k = sys.argv[1:3]; L = pd.read_parquet(f"{o}/labels_lat_gcol_ok.parquet")
b = L[L.asl.str.contains(f"/gv1b{k}/") | L.asl.str.contains(f"/gv1b{k}_rerun/")]
b.to_parquet(f"{o}/labels_lat_gcol_b{k}.parquet"); print("nav split", k, len(b)); sys.exit(0 if len(b) else 3)
PYEOF
  rc=$?; [ $rc = 3 ] && continue; [ $rc = 0 ] || { say "nav split FAILED b$k"; exit 1; }
  $CPU $DG/nav_conflict.py --labels $O/labels_lat_gcol_b$k.parquet --coc $D/coc/gcol_v1/b$k --out $O/nav_b$k.parquet --workers 6 >> $O/nav.log 2>&1 || { say "nav FAILED b$k"; exit 1; }
done
say "nav done"
$CPU $DG/lat_plan_c.py --labels $O/labels_lat_gcol_ok.parquet --out $O/latc_gcol.parquet --workers 8 2>&1 | grep -v Creating >> $LOG
[ -f $O/latc_gcol.parquet ] || { say "lat_plan_c FAILED"; exit 1; }
say "building the manifest (G1 rows + SFT rows)"
cd $DG && $CPU build_lat_manifest.py --src "G1:$O/labels_lat_gcol_ok.parquet:$O/latc_gcol.parquet:$D/packs/rlat_gcol:$O/nav_b*.parquet" \
  --coc "$D/coc/gcol_v1/b*" --sft $D/manifest/sft_no_test40.parquet --out $GM/g1 > $G/logs/g1_manifest.log 2>&1 || { say "manifest FAILED (logs/g1_manifest.log)"; exit 1; }
say "manifest: $(tail -2 $G/logs/g1_manifest.log | tr '\n' ' ' | cut -c1-250)"
cd $R5 && nice -n 19 $PY -I cap_push.py $GM/g1_dag.parquet $GM/g1_dag.labels.npz 1.0 $GM/g1_cap --workers 12 2>&1 | grep -v "Creating\|Dropping" >> $LOG || { say "cap FAILED"; exit 1; }
nice -n 19 $PY -I $R5/cell_balance.py $GM/g1_cap.parquet 0.5 2.0 --cap 3 --write $GM/g1_w.parquet > $G/logs/g1_cells.txt 2>&1 || { say "9-cell FAILED"; exit 1; }
say "cap + 9-cell done ($(grep concentration $G/logs/g1_cells.txt | cut -c1-150))"
cd $G && nice -n 19 $PY -I gweights.py $GM/g1_w.parquet $GM/g1_gw.parquet --workers 12 >> $LOG 2>&1 || { say "guard weights FAILED"; exit 1; }
nice -n 19 $PY -I b_residual.py $GM/g1_gw.parquet $GM/g1_cap.labels.npz $GM/g1b_dag --workers 12 >> $LOG 2>&1 || { say "B targets FAILED"; exit 1; }
ln -f $GM/g1_sft.parquet $GM/g1b_sft.parquet 2>/dev/null || cp $GM/g1_sft.parquet $GM/g1b_sft.parquet
# held-out lateral rows (val scenes) get the same cap + B targets, so the checkpoint plans are measured against the targets trained on
if [ -f $GM/g1_vallat.parquet ]; then
  cd $R5 && nice -n 19 $PY -I cap_push.py $GM/g1_vallat.parquet $GM/g1_vallat.labels.npz 1.0 $GM/g1_vallat_cap --workers 12 2>&1 | grep -v "Creating\|Dropping" >> $LOG \
    && cd $G && nice -n 19 $PY -I b_residual.py $GM/g1_vallat_cap.parquet $GM/g1_vallat_cap.labels.npz $GM/g1b_vallat --workers 12 >> $LOG 2>&1 || say "vallat cap/B FAILED (training goes on)"
fi
touch $G/logs/G1_DATA_DONE; say "G1_DATA_DONE: $GM/g1b_dag.parquet + .labels.npz, $GM/g1b_sft.parquet"

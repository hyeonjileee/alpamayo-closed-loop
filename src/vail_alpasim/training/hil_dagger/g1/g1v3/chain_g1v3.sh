#!/bin/bash
# G1 final + hybrid nav + guard v3 over 441 (qsel 10-23 06:4x, D273), the way the remote does G1 225 v3 (D256 method):
#   A = the 189 scenes whose v1 raw was deleted (no replay possible) -> eval441_g1sfinal_gon3a (started 06:36 by hand)
#   B = the replay's diverging scenes among the 252 kept + 20 controls -> eval441_g1sfinal_gon3b (after A frees the GPUs)
#   controls must be identical to v1 (same_runs.py: score, status, EGO track bit for bit); G1 final gv3 over 441 = v1 roots
#   + A + B (later roots override), judged against LON-D50 hyb gv3 with judge_metrics (--no-side).
#   setsid nohup bash chain_g1v3.sh > /dev/null 2>&1 < /dev/null &      log: chain.out
set -u
G=${SFT_ROOT}/analysis/qsel/gdagger/g1v3; RG=${SFT_ROOT}/analysis/qsel/route_guard; W=$RG/remote441; L=$G/chain.out
PY=${ALPASIM_ROOT}/.venv/bin/python; LORA=${SFT_ROOT}/analysis/qsel/gdagger/runs/g1/lora_final.pt
V1R="${SFT_ROOT}/eval441_g1sfinal_gon ${SFT_ROOT}/eval441_g1sfinal_gon_rerun"; A=${SFT_ROOT}/eval441_g1sfinal_gon3a; B=${SFT_ROOT}/eval441_g1sfinal_gon3b
say() { echo "$(date '+%m-%d %H:%M') $*" >> $L; }
join_existing() { local o="" r; for r in "$@"; do [ -d "$r" ] && o="$o,$r"; done; echo "${o#,}"; }
say "chain start"
# 1. replays (v3 list + v1 self-check)
until [ -s $G/replay_v3.json ] && [ -s $G/replay_v1check.json ]; do sleep 60; done
chk=$($PY -I -c "import json; s=json.load(open('$G/replay_v1check.json'))['summary']; print(s['diverge'], s['mismatch_calls'], s['scenes'])")
say "v1 self-check (diverge, mismatch calls, scenes): $chk"
if [ "${chk% *}" = "0 0" ]; then sort -u $G/replay_v3_diverge.txt $G/replay_v3_controls.txt > $G/listB.txt
else say "self-check not clean -> B runs all 252 kept scenes"; cp $G/withasl.txt $G/listB.txt; fi
say "v3 replay: $($PY -I -c "import json; print(json.load(open('$G/replay_v3.json'))['summary'])"); B = $(wc -l < $G/listB.txt) scenes"
# 2. B once A is done (run_guard_any waits for free GPUs by itself)
until grep -q "G_DONE" $RG/logs/g1sfinal_v3a.out 2>/dev/null; do sleep 60; done
say "A done; starting B"
(cd $RG && setsid nohup bash copy_guard_logs_any.sh "eval441_g1sfinal_gon3b" "g1sfinal_v3b" > $G/copy_b.err 2>&1 < /dev/null &)
EXPECT_LORA=$LORA bash $RG/run_guard_any.sh hyb_g1sfinal_gon3 $G/listB.txt g1sfinal_v3b 63000 $B 0,1,2,3 40
grep -q "G_DONE" $RG/logs/g1sfinal_v3b.out || { say "B did not finish (see $RG/logs/g1sfinal_v3b.out)"; exit 1; }
# 3. controls: slim both sides, then same_runs
$PY -I - $G $B <<'EOF' >> $L 2>&1
import glob, sys
sys.path.insert(0, "${HOME}/jm/SFT/sft")
import slim_rollouts as SL
G, B = sys.argv[1:3]
ctl = open(f"{G}/replay_v3_controls.txt").read().split(); n = 0
for root in ("${SFT_ROOT}/eval441_g1sfinal_gon", "${SFT_ROOT}/eval441_g1sfinal_gon_rerun", B, B + "_rerun"):
    for sc in ctl:
        for asl in glob.glob(f"{root}/c*/rollouts/{sc}/*/rollout.asl"):
            if not SL.valid(asl.replace("rollout.asl", "rollout_slim.npz")): SL.slim_one(asl); n += 1
print("slimmed for controls:", n)
EOF
(cd ${HOME}/remote441_guard && PYTHONPATH=${HOME}/jm/SFT/sft $PY same_runs.py --a $V1R --b $B ${B}_rerun --scenes $G/replay_v3_controls.txt --out $G/controls.json >> $L 2>&1)
say "controls identical to v1: $($PY -I -c "import json; print(json.load(open('$G/controls.json'))['summary'])")"
# 4. judge (G1 final gv3 over 441 = v1 + A + B)
V3L=$(sed "s#/data${DATA_ROOT}/jm441/#${SFT_ROOT}/#g" $W/remote_logs/v3_roots.txt | tr ' ' ',')
GV1=$(join_existing ${SFT_ROOT}/eval441_hyb_lond50_gon ${SFT_ROOT}/eval441_hyb_lond50_gon_rerun)
GF1=$(join_existing ${SFT_ROOT}/eval441_g1sfinal_gon ${SFT_ROOT}/eval441_g1sfinal_gon_rerun)
GF3=$(join_existing ${SFT_ROOT}/eval441_g1sfinal_gon ${SFT_ROOT}/eval441_g1sfinal_gon_rerun $A ${A}_rerun $B ${B}_rerun)
cd ${HOME}/jm/SFT/sft && OMP_NUM_THREADS=4 nice -n 19 $PY judge_metrics.py --no-side --ref "LON-D50 hyb gv3" --runs "G1 final gv3" "G1 final gv1" "LON-D50 hyb gv1" --out $W/judge_g1final_gv3 \
  --add "LON-D50 hyb gv3=$V3L" "G1 final gv3=$GF3" "G1 final gv1=$GF1" "LON-D50 hyb gv1=$GV1" > $G/judge.out 2>&1 && say "judge written: $W/judge_g1final_gv3/judge.md" || say "judge FAILED ($G/judge.out)"
say "G1V3_DONE"

#!/usr/bin/env bash
# Step 4 chain, full-week plan (D49). As soon as the GT-follow re-collection frees the GPUs:
#  1. verify gen_coc.py bitwise against the driver audit [GPU 0]; pack the re-collected scenes [CPU]
#  2. CoC + plan for the first-half states on GPUs 0-2 (GPU 3: night_pipeline tests, then joins)
#  3. closed-loop diagnosis (B858 Q3, N=16, harmonizer off) of the 962 re-collected scenes [4 GPUs],
#     then reruns of infrastructure errors (first-half 18 + new ones)
#  4. select + map-tag all scenes, now with failure windows for both halves
#  5. CoC + plan for the remaining scenes on GPUs 0-2 (GPU 3 joins again)
set -uo pipefail
WAIT_PID="$1"
PY=${ALPASIM_ROOT}/.venv/bin/python
SFT=${HOME}/jm/SFT/sft
COLLECT=${HOME}/jm/SFT/collect
IMG=jm-a15-b858q3-route:20260923-v1
LOG=${SFT_ROOT}/chain_coc.log
exec >>"$LOG" 2>&1
say() { echo "$(date '+%F %T') $*"; }

say "[chain2] waiting for GT-follow orchestrator $WAIT_PID"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
pkill -f "prefetch.py --out-root ${SFT_ROOT}/gtfollow_off_part2" || true
say "GT-follow re-collection finished; GPUs free"
cd "$SFT"
"$PY" pack_scenes.py --rollouts ${SFT_ROOT}/gtfollow_off_part2 --out ${SFT_ROOT}/packs/off --workers 16 \
    > ${SFT_ROOT}/packs/off_part2_pack.out 2>&1 &
PACK=$!

V=${SFT_ROOT}/packs/verify/clipgt-118a3400-83ce-4a64-98dd-f38f786be4b2
CH=${SFT_ROOT}/closedloop_off/c0012/driver
docker run --rm --gpus device=0 -v "$SFT":/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} -w /work/sft \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python "$IMG" gen_coc.py --verify \
    --pack "$V" --audit "$CH/b858-q3-audit.jsonl" --cache "$CH/adaptive-cache.jsonl" \
    --session ac2b13de-bee8-11f1-ae3e-b1d30d03f002 --max-calls 6 --out ${SFT_ROOT}/coc/verify_report.json \
    > ${SFT_ROOT}/coc/verify.out 2>&1
VRC=$?
tail -n 3 ${SFT_ROOT}/coc/verify.out
if [ "$VRC" != "0" ]; then
    say "VERIFY FAILED (rc=$VRC): not generating. See ${SFT_ROOT}/coc/verify.out"
    wait "$PACK"; exit 1
fi
SLACK=$("$PY" -c "
import json; r=json.load(open('${SFT_ROOT}/coc/verify_report.json'))
print(r[0]['tried'][-1]['pose_slack'])")
echo "$SLACK" > ${SFT_ROOT}/coc/POSE_SLACK
say "verified bitwise; pose slack $SLACK us"

gen_round() {  # states parquet, GPUs...  (workers claim scenes dynamically)
    local states="$1"; shift; local pids=()
    for g in "$@"; do
        docker run --rm --name "sft-coc-$g-$(date +%s)" --gpus device=$g -v "$SFT":/work/sft:ro -v ${SFT_ROOT}:${SFT_ROOT} \
            -w /work/sft -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python "$IMG" \
            gen_coc.py --states "$states" --out ${SFT_ROOT}/coc --worker $g --pose-slack "$SLACK" \
            >> ${SFT_ROOT}/coc/gen_g$g.out 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
}
no_coc_containers() { while docker ps --format '{{.Names}}' | grep -q '^sft-coc-'; do sleep 30; done; }

say "round 1: first-half states on GPUs 0-2"
gen_round ${SFT_ROOT}/states_off1/states_map.parquet 0 1 2
wait "$PACK"; chmod -R a+rX ${SFT_ROOT}/packs
say "round 1 workers done; packing: $(tail -n 1 ${SFT_ROOT}/packs/off_part2_pack.out)"
no_coc_containers
touch ${SFT_ROOT}/coc/ROUND1_DONE

cd "$COLLECT"
run() {  # out_root, then orchestrate.py arguments
    local out="$1"; shift
    say "start $out"
    "$PY" orchestrate.py "$@" --out-root "$out" > "$out.launch.log" 2>&1 &
    local orch=$!
    sleep 20
    "$PY" prefetch.py --out-root "$out" > "$out.prefetch.log" 2>&1 &
    wait "$orch"
    say "done  $out"
    sleep 20
}
run ${SFT_ROOT}/closedloop_off_part2 --mode closedloop --harmonizer off --select-harmonizer on \
    --slots "0:0,1:1,2:2,3:3" --chunk-size 12
"$PY" - <<'PYX'
import json, glob
bad = []
for m in glob.glob('${SFT_ROOT}/closedloop_off_part2/c*/chunk-manifest.json'):
    for r in json.load(open(m)).get('results') or []:
        if not r['passed'] and str(r.get('failure_reason') or '').startswith('<'):
            bad.append(r['clipgt_id'])
open('${SFT_ROOT}/closedloop_off_part2_infra_rerun.txt', 'w').write('\n'.join(bad) + '\n')
print('part2 infra errors:', len(bad))
PYX
run ${SFT_ROOT}/closedloop_off_rerun --mode closedloop --harmonizer off --select-harmonizer off \
    --scene-file ${SFT_ROOT}/closedloop_off_infra_rerun.txt --slots "1:0,3:2" --chunk-size 3
if grep -q clipgt ${SFT_ROOT}/closedloop_off_part2_infra_rerun.txt; then
    run ${SFT_ROOT}/closedloop_off_part2_rerun --mode closedloop --harmonizer off --select-harmonizer on \
        --scene-file ${SFT_ROOT}/closedloop_off_part2_infra_rerun.txt --slots "1:0,3:2" --chunk-size 3
fi

cd "$SFT"
"$PY" select_states.py --packs ${SFT_ROOT}/packs/off --closedloop ${SFT_ROOT}/closedloop_off ${SFT_ROOT}/closedloop_off_part2 \
    ${SFT_ROOT}/closedloop_off_rerun ${SFT_ROOT}/closedloop_off_part2_rerun \
    --out ${SFT_ROOT}/states_all --workers 16 > ${SFT_ROOT}/states_all.select.out 2>&1
"$PY" map_tags.py --states ${SFT_ROOT}/states_all --workers 12 > ${SFT_ROOT}/states_all.map.out 2>&1
say "all-scene states: $(grep -m1 '"states"' ${SFT_ROOT}/states_all/summary.json)"
say "round 2: remaining scenes on GPUs 0-2"
gen_round ${SFT_ROOT}/states_all/states_map.parquet 0 1 2
no_coc_containers
say "CoC generation finished: $(ls ${SFT_ROOT}/coc/clipgt-*.npz | wc -l) scenes"

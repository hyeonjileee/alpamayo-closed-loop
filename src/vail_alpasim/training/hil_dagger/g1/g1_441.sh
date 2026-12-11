#!/bin/bash
# ② G1 441 (10-23): the picked G1 checkpoint + hybrid nav + route guard v1, the full 441 on GPUs 0-3, after ① (pick with the user).
#   bash g1_441.sh <75|150|225|final>        (setsid nohup ... &)   log: logs/g1_441.out
# 1. image jm-a15-b858q3-sft:hyb_g1s<step>_gon from route_guard/deploy_guard (guard on; REACH / ESC flags 0 = v1 behaviour)
# 2. route_guard/run_guard_any.sh on scenes/eval441.txt -> ${SFT_ROOT}/eval441_g1s<step>_gon (+_rerun), port 60000
# 3. guard log copier (run_chunk.py does not copy route-guard.jsonl)
# 4. raw clean-up while it runs: every 10 min, finished chunks are slimmed and the raw rollout.asl of PASSED scenes with score >= 0.8 is
#    removed once their slim loads; failures and partials (< 0.8) keep their raw.
set -u
STEP=$1; G=${SFT_ROOT}/analysis/qsel/gdagger; RG=${SFT_ROOT}/analysis/qsel/route_guard; L=$G/logs/g1_441.out
LORA=$G/runs/g1/lora_step$STEP.pt; [ "$STEP" = final ] && LORA=$G/runs/g1/lora_final.pt
TAG=hyb_g1s${STEP}_gon; OUT=${SFT_ROOT}/eval441_g1s${STEP}_gon; NAME=g1s${STEP}_441
say() { echo "$(date '+%m-%d %H:%M') $*" >> $L; }
[ -f $LORA ] || { say "no checkpoint $LORA"; exit 1; }
say "build $TAG from $LORA"
( cd $RG/deploy_guard && GUARD_REACH=0 GUARD_ESC=0 ./build.sh $LORA $TAG on ) > $G/logs/build_$TAG.log 2>&1 || { say "build FAILED (logs/build_$TAG.log)"; exit 1; }
# check the built image itself (a cached build prints no RUN output, 10-23 02:24)
cfg=$(docker run --rm --entrypoint sh jm-a15-b858q3-sft:$TAG -c 'echo "$JM_ROUTE_GUARD $JM_GUARD_REACH $JM_GUARD_ESC $(sha256sum /app/jm_sft/lora.pt | cut -d" " -f1)"')
[ "$cfg" = "on 0 0 $(sha256sum $LORA | cut -d' ' -f1)" ] || { say "image check FAILED: got '$cfg' (want guard on, reach 0, esc 0, LoRA of $LORA)"; exit 1; }
say "image ok; 441 on GPUs 0-3 -> $OUT"
cd $RG && (setsid nohup bash copy_guard_logs_any.sh "eval441_g1s${STEP}_gon" "$NAME" > $G/logs/copy_$NAME.err 2>&1 < /dev/null &)
cd $G && (setsid nohup ${ALPASIM_ROOT}/.venv/bin/python -I $G/clean441.py $OUT $RG/logs/$NAME.out > $G/logs/clean_$NAME.out 2>&1 < /dev/null &)
cd $RG && EXPECT_LORA=$LORA bash run_guard_any.sh $TAG ${HOME}/jm/SFT/scenes/eval441.txt $NAME 60000 $OUT 0,1,2,3 40
say "441 finished ($RG/logs/$NAME.out)"

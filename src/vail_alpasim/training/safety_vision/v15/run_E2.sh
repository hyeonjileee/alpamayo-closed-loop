#!/bin/bash
# Edge-accuracy round 2 (EDGE_ACCURACY.md): road-edge labels without the scene lane bias (--raw-labels; the scorer's map, val182 and the
# offroad-target truths use bias 0, and V0's holdout errors follow the bias with slope -0.35 to -0.43). Starts after run_E.sh (E_ALL_DONE),
# on GPUs 1-3 (gpu_res_vmE_g<N> taken, released per run), then the 9-target case tables (vm_table_v15 on the v6esc target drives) for E0-E5.
#   E3 raw labels / E4 raw + --near-w 3 / E5 raw + --over 4
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs; VR=${SFT_ROOT}/vf_frames/vm_runs
V=${SFT_ROOT}/analysis/qsel/gate/vf/ctx_fv2b; ENC="--repo $V/dinov3_repo --weights $V/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
until grep -q E_ALL_DONE $VR/E_runs.log 2>/dev/null; do sleep 30; done
one() {
  local g=$1 n=$2; shift 2; local R=$VR/$n; mkdir -p $R; echo $g > $L/gpu_res_vmE_g$g
  cd $P && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 nice -n 19 $PY edge_train.py --out $R "$@" > $R/stdout.log 2>&1
  if grep -q TRAIN_DONE $R/train.log; then
    for sp in val_in h3 b2hold; do
      CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 nice -n 19 $PY vm_eval.py --ckpt $R/best_cal.pt --split $sp --out $R/pred_$sp.npz --index ${SFT_ROOT}/vf_frames/vm5 \
          --frames ${SFT_ROOT}/vf_frames $ENC --workers 6 > $R/eval_$sp.log 2>&1
    done
  fi
  echo "$(date '+%m-%d %H:%M') $n done" >> $VR/E_runs.log; }
case_tab() {  # case_tab <gpu> <name...>: 9-target tables
  local g=$1; shift
  for n in "$@"; do
    [ -s $VR/$n/best_cal.pt ] || continue
    cd $P && CUDA_VISIBLE_DEVICES=$g nice -n 19 $PY -I vm_table_v15.py --ckpt $VR/$n/best_cal.pt --asl-list $VR/vm_v15/oc9/asl_targets9.txt --out $VR/$n/table_oc9.parquet --every 4 $ENC > $VR/$n/table_oc9.log 2>&1
  done; }
(one 1 E3_raw --epochs 2 --clips 20000 --raw-labels; case_tab 1 E0_ctrl E3_raw; rm -f $L/gpu_res_vmE_g1) &
(one 2 E4_raw_near --epochs 2 --clips 20000 --raw-labels --near-w 3; case_tab 2 E1_near E4_raw_near; rm -f $L/gpu_res_vmE_g2) &
(one 3 E5_raw_over --epochs 2 --clips 20000 --raw-labels --over 4; case_tab 3 E2_over E5_raw_over; rm -f $L/gpu_res_vmE_g3) &
wait
echo "$(date '+%m-%d %H:%M') E2_ALL_DONE" >> $VR/E_runs.log

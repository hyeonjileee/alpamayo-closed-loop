#!/bin/bash
# Edge-accuracy round 2 (EDGE_ACCURACY.md), relaunched 20:4x with road-only epoch selection (edge_train.py): labels without the scene lane bias
# (--raw-labels), GPUs 1-3 (gpu_res_vmE_g1-3 held since 20:12), each followed by dg6 holdout predictions and the 9-target case table;
# E7 (raw + near + over) on the first GPU to free; case tables for the round-1 heads E0-E2 at the end.
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs; VR=${SFT_ROOT}/vf_frames/vm_runs
V=${SFT_ROOT}/analysis/qsel/gate/vf/ctx_fv2b; ENC="--repo $V/dinov3_repo --weights $V/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
one() {
  local g=$1 n=$2; shift 2; local R=$VR/$n; mkdir -p $R
  cd $P && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 nice -n 19 $PY edge_train.py --out $R "$@" > $R/stdout.log 2>&1
  if grep -q TRAIN_DONE $R/train.log; then
    for sp in val_in h3 b2hold; do
      CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 nice -n 19 $PY vm_eval.py --ckpt $R/best_cal.pt --split $sp --out $R/pred_$sp.npz --index ${SFT_ROOT}/vf_frames/vm5 \
          --frames ${SFT_ROOT}/vf_frames $ENC --workers 6 > $R/eval_$sp.log 2>&1
    done
    CUDA_VISIBLE_DEVICES=$g nice -n 19 $PY -I vm_table_v15.py --ckpt $R/best_cal.pt --asl-list $VR/vm_v15/oc9/asl_targets9.txt --out $R/table_oc9.parquet --every 4 $ENC > $R/table_oc9.log 2>&1
  fi
  echo "$(date '+%m-%d %H:%M') $n done" >> $VR/E_runs.log; }
tab() { local g=$1 n=$2; cd $P && CUDA_VISIBLE_DEVICES=$g nice -n 19 $PY -I vm_table_v15.py --ckpt $VR/$n/best_cal.pt --asl-list $VR/vm_v15/oc9/asl_targets9.txt --out $VR/$n/table_oc9.parquet --every 4 $ENC > $VR/$n/table_oc9.log 2>&1; }
(one 1 E3_raw --epochs 2 --clips 20000 --raw-labels; one 1 E7_raw_near_over --epochs 2 --clips 20000 --raw-labels --near-w 3 --over 4; rm -f $L/gpu_res_vmE_g1) &
(one 2 E4_raw_near --epochs 2 --clips 20000 --raw-labels --near-w 3; tab 2 E0_ctrl; tab 2 E1_near; rm -f $L/gpu_res_vmE_g2) &
(one 3 E5_raw_over --epochs 2 --clips 20000 --raw-labels --over 4; tab 3 E2_over; rm -f $L/gpu_res_vmE_g3) &
wait
echo "$(date '+%m-%d %H:%M') E3_ALL_DONE" >> $VR/E_runs.log

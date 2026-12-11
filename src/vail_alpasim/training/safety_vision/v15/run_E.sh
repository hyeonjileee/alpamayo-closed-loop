#!/bin/bash
# Edge-accuracy variants (EDGE_ACCURACY.md): edge_train.py from the stage-2 x head, one GPU each,
# 2 epochs x 20k clips, then vm_eval.py on val_in / h3 / b2hold with the packaged best_cal.pt. GPUs 1-3 were free with no reservation of anyone
# but this session's light-head chain (gpu_res_vmL_g0, GPU 0); reservations gpu_res_vmE_g<N> taken before launch, each released when its run ends.
#   E0 control (more training, same loss) / E1 near-range weighted loss (--near-w 3) / E2 near-edge clips oversampled (--over 4)
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs; VR=${SFT_ROOT}/vf_frames/vm_runs
V=${SFT_ROOT}/analysis/qsel/gate/vf/ctx_fv2b; ENC="--repo $V/dinov3_repo --weights $V/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
one() {  # one <gpu> <name> <args...>
  local g=$1 n=$2; shift 2; local R=$VR/$n; mkdir -p $R
  cd $P && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 nice -n 19 $PY edge_train.py --out $R "$@" > $R/stdout.log 2>&1
  if grep -q TRAIN_DONE $R/train.log; then
    for sp in val_in h3 b2hold; do
      CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 nice -n 19 $PY vm_eval.py --ckpt $R/best_cal.pt --split $sp --out $R/pred_$sp.npz --index ${SFT_ROOT}/vf_frames/vm5 \
          --frames ${SFT_ROOT}/vf_frames $ENC --workers 6 > $R/eval_$sp.log 2>&1
    done
  fi
  rm -f $L/gpu_res_vmE_g$g; echo "$(date '+%m-%d %H:%M') $n done" >> $VR/E_runs.log; }
one 1 E0_ctrl --epochs 2 --clips 20000 &
one 2 E1_near --epochs 2 --clips 20000 --near-w 3 &
one 3 E2_over --epochs 2 --clips 20000 --over 4 &
wait
echo "$(date '+%m-%d %H:%M') E_ALL_DONE" >> $VR/E_runs.log

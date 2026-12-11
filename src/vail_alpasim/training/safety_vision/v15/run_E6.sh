#!/bin/bash
# Edge-accuracy item 4 (EDGE_ACCURACY.md): the deep edge branch (own copies of stage-3 blocks 8-9 + memory front-end + x query, edge_deep.py),
# raw labels + near-range weighted loss, GPU 0 (gpu_res_vmE_g0 held since 20:40, released at the end). Bench of the smoke checkpoint: +14 MiB,
# +7 ms per predict (74 -> 81 ms) vs X_v14_xsep4. Then dg6 holdout predictions and the 9-target case table.
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs; VR=${SFT_ROOT}/vf_frames/vm_runs; R=$VR/E6_deep
V=${SFT_ROOT}/analysis/qsel/gate/vf/ctx_fv2b; ENC="--repo $V/dinov3_repo --weights $V/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
mkdir -p $R; trap 'rm -f $L/gpu_res_vmE_g0' EXIT
cd $P && CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 nice -n 19 $PY edge_deep.py train --out $R --epochs 2 --clips 20000 --raw-labels --near-w 3 --workers 6 > $R/stdout.log 2>&1
grep -q TRAIN_DONE $R/train.log || { echo "$(date '+%m-%d %H:%M') E6 train failed" >> $VR/E_runs.log; exit 1; }
for sp in val_in h3 b2hold; do CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 nice -n 19 $PY edge_deep.py eval --out $R --split $sp --workers 6 > $R/eval_$sp.log 2>&1; done
CUDA_VISIBLE_DEVICES=0 nice -n 19 $PY edge_deep.py table --ckpt $R/deep.pt --asl-list $VR/vm_v15/oc9/asl_targets9.txt --out $R/table_oc9.parquet --every 4 $ENC > $R/table_oc9.log 2>&1
echo "$(date '+%m-%d %H:%M') E6_deep done" >> $VR/E_runs.log

#!/bin/bash
# Edge accuracy, final val182 test (EDGE_ACCURACY.md): GT-follow tables of the 182 val182 scenes (0.4 s cadence, as stage 2) for E4_raw_near
# (selected on val_in) and E6_deep (best on both dg6 holdouts), GPUs 2 / 3; bench V0 vs E6 twice each on GPU 0. Reservations gpu_res_vmE_g0/2/3.
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs; VR=${SFT_ROOT}/vf_frames/vm_runs
V=${SFT_ROOT}/analysis/qsel/gate/vf/ctx_fv2b; ENC="--repo $V/dinov3_repo --weights $V/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
BA=${SFT_ROOT}/lond_r3/b05/c0036/rollouts/clipgt-d973bef0-7650-4f26-9581-bfb7bef29312/55491eca-cbe1-11f1-8402-71d7ee5e0705/rollout.asl
for g in 0 2 3; do echo $g > $L/gpu_res_vmE_g$g; done; trap 'rm -f $L/gpu_res_vmE_g0 $L/gpu_res_vmE_g2 $L/gpu_res_vmE_g3' EXIT
cd $P
(CUDA_VISIBLE_DEVICES=2 nice -n 19 $PY -I vm_table_v15.py --ckpt $VR/E4_raw_near/best_cal.pt --asl-list $VR/X_v14_xsep4/gf182_asl.txt --out $VR/E4_raw_near/table_gf182.parquet --every 4 $ENC > $VR/E4_raw_near/table_gf182.log 2>&1; rm -f $L/gpu_res_vmE_g2) &
(CUDA_VISIBLE_DEVICES=3 nice -n 19 $PY edge_deep.py table --ckpt $VR/E6_deep/deep.pt --asl-list $VR/X_v14_xsep4/gf182_asl.txt --out $VR/E6_deep/table_gf182.parquet --every 4 $ENC > $VR/E6_deep/table_gf182.log 2>&1; rm -f $L/gpu_res_vmE_g3) &
(for i in 1 2; do CUDA_VISIBLE_DEVICES=0 nice -n 19 $PY vm_bench.py --ckpt $VR/X_v14_xsep4/best_cal.pt --asl $BA $ENC 2>&1 | grep -v Warning
   CUDA_VISIBLE_DEVICES=0 nice -n 19 $PY edge_deep.py bench --ckpt $VR/E6_deep/deep.pt --asl $BA $ENC 2>&1 | grep -v Warning; done > $VR/E6_deep/bench.txt; rm -f $L/gpu_res_vmE_g0) &
wait; echo "$(date '+%m-%d %H:%M') E182_DONE" >> $VR/E_runs.log

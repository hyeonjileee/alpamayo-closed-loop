#!/bin/bash
# After chain_LC.sh (LC_DONE): the selected light_crop.py model predicts the rule-screen frame sets (closed-loop v6esc, val182 GT-follow,
# dg6 holdouts) and is benchmarked (light_crop_bench.py, 2 rounds), on one local GPU at the back of the queue (same isfree rule as
# chain_LC.sh; holds gpu_res_vmLC_g<N> until it exits).
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs
R=${SFT_ROOT}/vf_frames/vm_runs/LC_light; LOG=$R/chain.log; F=${SFT_ROOT}/vf_frames/vm_runs/vm_v15/lightcl
ASL=$(head -1 ${SFT_ROOT}/vf_frames/vm_runs/vm_v15/val182_gf_asl.txt)
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $LOG; }
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{if eq .Count -1}}all {{end}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c 2>/dev/null; done | tr ',' ' '; }
isfree() { local g=$1; echo " $(bound) " | grep -qwE "$g|all" && return 1; ls $L/gpu_res_* > /dev/null 2>&1 && return 1
           [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g)" ] || return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
until grep -q LC_DONE $LOG; do sleep 20; done
S=$(cat $R/SELECTED); G=""
while [ -z "$G" ]; do for g in 0 1 2 3; do if isfree $g; then sleep 60; if isfree $g; then G=$g; break; fi; fi; done; [ -z "$G" ] && sleep 30; done
echo $G > $L/gpu_res_vmLC_g$G; trap 'rm -f ${SFT_ROOT}/dagger/logs/gpu_res_vmLC_g$G' EXIT
say "predict/bench with $S on GPU $G"
cd $P
for s in cl gf182 dg6; do CUDA_VISIBLE_DEVICES=$G nice -n 19 $PY light_crop.py predict --out $F/pred_$s.parquet --ckpt $R/$S/best.pt --frames $F/frames_$s.parquet --workers 6 >> $R/predict.log 2>&1; done
for i in 1 2; do CUDA_VISIBLE_DEVICES=$G nice -n 19 $PY light_crop_bench.py --ckpt $R/$S/best.pt --asl $ASL 2>&1 | grep -v Warning; done > $R/bench.txt
say "predict: $(grep wrote $R/predict.log | tr '\n' ';'); bench: $(tr '\n' ';' < $R/bench.txt)"
say "LC2_DONE"

#!/bin/bash
# Traffic-light crop classifier (LIGHT_CROP_RULES.md): light_crop.py, three
# variants fixed before results, one local GPU each, at the back of the GPU queue (a GPU counts as free with no docker container bound, no
# compute process, < 2 GB used, nobody holding a gpu_res_* file, twice 2 min apart). Holds gpu_res_vmLC_g<N> per variant until it exits.
#   A resnet18, tele crop          B resnet18, tele + wide crops          C mobilenet_v3_small, tele crop
# Selection (fixed): the variant / epoch with the best val_in balanced accuracy (light_crop.py keeps each variant's best epoch); only the
# selected one is then evaluated once on h3 / b2hold / eval_light / eval_light_claude.
#   setsid nohup bash chain_LC.sh > ${SFT_ROOT}/vf_frames/vm_runs/LC_light/chain.out 2>&1 < /dev/null &
set -u
P=${SFT_ROOT}/analysis/perc/vm_v15; PY=${ALPASIM_ROOT}/.venv/bin/python; L=${SFT_ROOT}/dagger/logs
R=${SFT_ROOT}/vf_frames/vm_runs/LC_light; LOG=$R/chain.log
mkdir -p $R
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $LOG; }
bound() { for c in $(docker ps -q); do docker inspect --format '{{range .HostConfig.DeviceRequests}}{{if eq .Count -1}}all {{end}}{{range .DeviceIDs}}{{.}} {{end}}{{end}}' $c 2>/dev/null; done | tr ',' ' '; }
isfree() { local g=$1; echo " $(bound) " | grep -qwE "$g|all" && return 1; ls $L/gpu_res_* 2>/dev/null | grep -qv "gpu_res_vmLC_" && return 1
           [ -f $L/gpu_res_vmLC_g$g ] && return 1
           [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g)" ] || return 1
           [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $g)" -lt 2000 ]; }
pick() {   # pick -> echo a reserved free GPU id (waits)
  while true; do
    for g in 0 1 2 3; do
      if isfree $g; then sleep 120; if isfree $g; then
        exec 9>$L/gpu_pick.lock; flock 9
        if isfree $g; then echo $g > $L/gpu_res_vmLC_g$g; flock -u 9; echo $g; return; fi; flock -u 9
      fi; fi
    done
    sleep 60
  done; }
run() {   # run NAME ARCH CAMS
  local n=$1 g; g=$(pick); say "$n: GPU $g reserved"
  ( trap "rm -f $L/gpu_res_vmLC_g$g" EXIT
    cd $P && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 nice -n 19 $PY light_crop.py train --out $R/$n --arch $2 --cams $3 --epochs 6 --clips 24000 \
        --bs 64 --lr 3e-4 --workers 5 > $R/$n.stdout 2>&1
    say "$n: $(grep -E 'TRAIN_DONE|Error' $R/$n/train.log $R/$n.stdout | tail -1 | cut -c1-200); GPU $g released" ) &
}
say "queued"
run A resnet18 t; run B resnet18 tw; run C mnv3s t
wait
best=""; bb=-1
for n in A B C; do
  v=$(grep -h "EPOCH" $R/$n/train.log 2>/dev/null | sed -E 's/.* bal ([0-9.]+) .*/\1/' | sort -g | tail -1)
  say "$n best val_in bal $v"
  [ -n "$v" ] && awk -v a=$v -v b=$bb 'BEGIN{exit !(a>b)}' && { bb=$v; best=$n; }
done
say "selected $best (val_in bal $bb)"
echo $best > $R/SELECTED
g=$(pick); say "eval: GPU $g reserved"
cd $P && CUDA_VISIBLE_DEVICES=$g nice -n 19 $PY light_crop.py eval --out $R/$best --workers 6 > $R/eval.stdout 2>&1
rm -f $L/gpu_res_vmLC_g$g
say "eval: $(grep -h 'EVAL ' $R/$best/train.log | cut -c16-200 | tr '\n' ';')"
say "LC_DONE"

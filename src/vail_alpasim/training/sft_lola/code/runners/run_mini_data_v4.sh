#!/bin/bash
# DAgger round-0 mini-test data v4 and dagger_val v4 (planner v3p, D94): the same states as v2/v3, relabelled
# labels -> in-image QA -> packs (added to the v2 pack folders: union of the v2, v3 and v4 states, so the v2 / v3 manifests
# stay valid) -> route-prompt conflicts on the new labels, dropped together with the v2 rule's flags (D92) -> manifests ->
# eval prep
# CPU: SFT runs share the machine (D92 note): at most 12 workers, pinned to cores 32-47, nice 19
set -e -o pipefail
cd ${HOME}/jm/SFT/sft/dagger
PY="taskset -c 32-47 nice -n 19 ${ALPASIM_ROOT}/.venv/bin/python -I"
S=${SFT_ROOT}/dagger/states; L=${SFT_ROOT}/dagger/labels; P=${SFT_ROOT}/dagger/packs; M=${SFT_ROOT}/dagger/manifest
C=${SFT_ROOT}/dagger/coc
cp planner.py ${SFT_ROOT}/dagger/oracle/v3/planner_used_data_v4.py
# the code this data was made with (readiness audit: freeze the code, record hashes, do not edit until evaluated)
sha256sum planner.py labels.py label_qa.py nav_conflict.py build_dagger_manifest.py pack.py eval_dagger.py train_dagger.py \
    gate_g2.py states.py coc_from_rollout.py ${SFT_ROOT}/dagger/dagger_rules.json > ${SFT_ROOT}/dagger/code_sha256_data_v4.txt
date '+%m-%d %H:%M start' >> ${SFT_ROOT}/dagger/code_sha256_data_v4.txt
for X in r0_mini valwk_inf; do
  $PY labels.py --states $S/states_${X}_v2.parquet --out $L/labels_${X}_v4.parquet --workers 10
  $PY label_qa.py prep --labels $L/labels_${X}_v4.parquet --out $L/qa_in_${X}_v4.npz --workers 10
  docker run --rm --gpus 0 --network none --user $(id -u):$(id -g) -v ${HOME}/jm/SFT/sft/dagger:/work:ro -v $L:/qa \
      --entrypoint python jm-a15-b858q3-sft:v2wkf /work/label_qa.py rt --inp /qa/qa_in_${X}_v4.npz --out /qa/qa_out_${X}_v4.npz
  $PY label_qa.py merge --labels $L/labels_${X}_v4.parquet --qa $L/qa_out_${X}_v4.npz --out $L/labels_${X}_v4_qa.parquet
  $PY - "$X" <<'PYEOF'
import sys, pandas as pd, numpy as np
x = sys.argv[1]
s = pd.read_parquet(f"${SFT_ROOT}/dagger/states/states_{x}_v2.parquet")
key = lambda d: d.asl + "|" + d.t0_us.astype(np.int64).astype(str)
l = pd.read_parquet(f"${SFT_ROOT}/dagger/labels/labels_{x}_v4_qa.parquet")
ok = set(key(l[l.ok.astype(bool)]))
s3 = s[key(s).isin(ok)]
s3.to_parquet(f"${SFT_ROOT}/dagger/states/states_{x}_v4_ok.parquet")
s2 = pd.read_parquet(f"${SFT_ROOT}/dagger/states/states_{x}_v2_ok.parquet")
s_v3 = pd.read_parquet(f"${SFT_ROOT}/dagger/states/states_{x}_v3_ok.parquet")
u = pd.concat([s2, s_v3, s3]).drop_duplicates(["asl", "t0_us"])
u.to_parquet(f"${SFT_ROOT}/dagger/states/states_{x}_v2v3v4_ok_union.parquet")
print(x, len(s3), "states ok (v4);", len(u), "to pack (union with v2, v3); label outcomes", l.why.fillna("ok").value_counts().to_dict())
PYEOF
done
$PY pack.py --states $S/states_r0_mini_v2v3v4_ok_union.parquet --out $P/r0_v2 --workers 10
$PY pack.py --states $S/states_valwk_inf_v2v3v4_ok_union.parquet --out $P/valwk_v2 --workers 10
$PY nav_conflict.py --labels $L/labels_valwk_inf_v4_qa.parquet --coc $C/valwk --out $L/nav_conflict_valwk_inf_v4.parquet --workers 4 \
    > $L/nav_conflict_valwk_inf_v4.log 2>&1
$PY nav_conflict.py --labels $L/labels_r0_mini_v4_qa.parquet --coc $C/r0 --out $L/nav_conflict_r0_mini_v4.parquet --workers 10 \
    > $L/nav_conflict_r0_mini_v4.log 2>&1
$PY build_dagger_manifest.py --states $S/states_r0_mini_v2.parquet --labels $L/labels_r0_mini_v4_qa.parquet \
    --coc $C/r0 --packs $P/r0_v2 --nav-conflict $L/nav_conflict_r0_mini_v4.parquet $L/nav_conflict_r0_mini_v2.v2rule.parquet \
    --drop-map-trap-scenes --out $M/mini_r0_v4
$PY build_dagger_manifest.py --states $S/states_valwk_inf_v2.parquet --labels $L/labels_valwk_inf_v4_qa.parquet \
    --coc $C/valwk --packs $P/valwk_v2 --nav-conflict $L/nav_conflict_valwk_inf_v4.parquet $L/nav_conflict_valwk_inf_v2.v2rule.parquet \
    --drop-map-trap-scenes \
    --out $M/dagger_val_wk_v4
$PY eval_dagger.py prep --manifest $M/dagger_val_wk_v4.parquet --out $M/dagger_val_wk_v4.gt.npz
sha256sum $M/mini_r0_v4.parquet $M/mini_r0_v4.labels.npz $M/dagger_val_wk_v4.parquet $M/dagger_val_wk_v4.labels.npz \
    $M/dagger_val_wk_v4.gt.npz >> ${SFT_ROOT}/dagger/code_sha256_data_v4.txt
date '+%m-%d %H:%M done' >> ${SFT_ROOT}/dagger/code_sha256_data_v4.txt
echo MINI_DATA_V4_DONE

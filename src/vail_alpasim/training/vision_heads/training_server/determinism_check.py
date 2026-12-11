#!/usr/bin/env python3
"""Does a lean value-function driver (no pair candidates: Q3's block sampled alone) reproduce gv5e exactly while it keeps Q3?
Per drive, inferences in call order of the image run and the gv5e reference run of the same smoke (same scene, GPU, seeds): CoC hash
and prediction hash compared up to the first decision where the value function switched (after that the drives diverge by design).
    python -I determinism_check.py IMAGE_AUDIT.jsonl REFERENCE_AUDIT.jsonl"""
import json, sys
def load(f):
    by = {}
    for l in open(f):
        try: x = json.loads(l)
        except Exception: continue
        if x.get("event") == "inference": by.setdefault(x.get("session_uuid"), []).append(x)
    return [sorted(v, key=lambda r: r.get("call_index", 0)) for v in by.values()]
img, ref = load(sys.argv[1]), load(sys.argv[2])
# drives pair up by order of their first CoC hash sequence (same scenes, same order in both runs)
ref_by_first = {tuple(r.get("coc_sha256") for r in d[:2]): d for d in ref}
tot_same_pred = tot_cmp = 0
for d in img:
    key = tuple(r.get("coc_sha256") for r in d[:2]); r_ = ref_by_first.get(key)
    if r_ is None: print("drive without a reference match (first CoCs differ)"); continue
    first_sw = next((i for i, r in enumerate(d) if ((r.get("guidance") or [{}])[0].get("vf_pair") != "q3" or float((r.get("guidance") or [{}])[0].get("vf_k", 1.0) or 1.0) != 1.0)), len(d))
    n = min(first_sw, len(r_)); same_coc = sum(d[i].get("coc_sha256") == r_[i].get("coc_sha256") for i in range(n)); same_pred = sum(d[i].get("prediction_sha256") == r_[i].get("prediction_sha256") for i in range(n))
    tot_same_pred += same_pred; tot_cmp += n
    print(f"drive {str(d[0].get('session_uuid'))[:8]}: {len(d)} decisions, first switch at {first_sw}; before it: CoC identical {same_coc}/{n}, plan identical {same_pred}/{n}")
print(f"TOTAL plans identical before the first switch: {tot_same_pred}/{tot_cmp}")

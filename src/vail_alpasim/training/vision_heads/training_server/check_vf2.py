#!/usr/bin/env python3
"""Check of a value-function driver run (D314): inferences, vf errors, rear frames seen, guard previews that moved a candidate, picks by
pair / k, inference time (median / p90 / max, vs the gate runs' 2.91 s median), the value-function part (vf_ms - vf_cand_ms) and the
rear encoder time, driver VRAM max (host samples) < 16,384 MiB. Prints SMOKE OK when there are inferences, no errors, VRAM fits.
v2 (10-25, vfg2 with the time-aware heads): also the heads' time (vf_heads_ms median / p90 / max),
how often each group was missing, the geometric picks, and the inference time against a reference median (--ref-median, default 3.07 s
= vfg1p's remote smoke): SMOKE OK also needs the median within +5 % of it.
    python -I check_vf2.py --roots R [R ...] --vram V [--ref-median 3.07]"""
import argparse, glob, json, re
from collections import Counter
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--vram", required=True); ap.add_argument("--ref-median", type=float, default=3.07); a = ap.parse_args()
infs = []
for r in a.roots:
    for f in sorted(glob.glob(f"{r}/c*/driver/b858-q3-audit.jsonl")):
        for line in open(f):
            try: x = json.loads(line)
            except Exception: continue
            if x.get("event") == "inference": infs.append(x)
g0 = []
for x in infs:
    g = x.get("guidance") or [{}]
    g0.append(g[0] if isinstance(g, list) else {k: v for k, v in re.findall(r"'(vf_[a-z_]+)': ([^,}\]]+)", str(g))})
el = np.array([x.get("inference_elapsed_s", np.nan) for x in infs], float)
num = lambda k: np.array([float(g.get(k)) for g in g0 if g.get(k) not in (None, "None")], float)
errs = sum("vf_error" in g for g in g0); rear = [g.get("vf_rear_ok") for g in g0]; fires = [sum(g.get("vf_guard_fired") or []) for g in g0 if isinstance(g.get("vf_guard_fired"), list)]
v = [float(x) for x in open(a.vram).read().split() if x.strip()] if Path(a.vram).exists() else []
vf_ms, cand_ms, rear_ms, heads_ms = num("vf_ms"), num("vf_cand_ms"), num("vf_rear_ms"), num("vf_heads_ms")
miss = Counter(k for g in g0 if isinstance(g.get("vf_heads_missing"), dict) for k, v in g["vf_heads_missing"].items() if v)
out = {"inferences": len(infs), "vf_errors": errs, "rear_ok": sum(1 for r in rear if r in (True, "True")), "rear_missing": sum(1 for r in rear if r in (False, "False")),
       "guard_moved_candidates_per_inference": round(float(np.mean(fires)), 2) if fires else None,
       "pair_share": dict(Counter(str(g.get("vf_pair")) for g in g0).most_common()), "k_share": dict(Counter(str(g.get("vf_k")) for g in g0).most_common()),
       "time_median": round(float(np.nanmedian(el)), 3) if len(el) else None, "time_p90": round(float(np.nanpercentile(el, 90)), 3) if len(el) else None,
       "time_max": round(float(np.nanmax(el)), 3) if len(el) else None,
       "vf_part_ms_median": round(float(np.median(vf_ms - cand_ms)), 1) if len(vf_ms) and len(cand_ms) == len(vf_ms) else None,
       "rear_ms_median": round(float(np.median(rear_ms)), 1) if len(rear_ms) else None, "driver_vram_max_mib": max(v) if v else None,
       "heads_ms_median": round(float(np.median(heads_ms)), 1) if len(heads_ms) else None, "heads_ms_p90": round(float(np.percentile(heads_ms, 90)), 1) if len(heads_ms) else None,
       "heads_ms_max": round(float(np.max(heads_ms)), 1) if len(heads_ms) else None, "heads_missing": dict(miss),
       "time_vs_ref": round(float(np.nanmedian(el)) / a.ref_median - 1, 4) if len(el) else None,
       "errors_sample": [g.get("vf_error") for g in g0 if "vf_error" in g][:3]}
print(json.dumps(out))
ok = len(infs) > 0 and errs == 0 and bool(v) and max(v) < 16384 and len(el) > 0 and float(np.nanmedian(el)) <= 1.05 * a.ref_median
print("SMOKE OK" if ok else "SMOKE FAIL")

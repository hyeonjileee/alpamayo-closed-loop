#!/usr/bin/env python3
"""vfg3 smoke check (10-25 09:2x): on top of check_vf2.py's numbers, the stage-1 paths of the vfg3 driver per inference - collision head
(vf_coll: candidates vetoed, highest P), lk-only cooldown (vf_lk_cool; an lk pick while the cooldown is running would be a bug), side veto,
errors - plus the pick sequence per drive (. = Q3 kept, l = lk, g = go, t = ts, p = pair, k = Q3 re-timed).
    python -I check_vfg3.py ROOT [ROOT ...]"""
import glob, json, sys
from collections import Counter
for root in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(f"{root}/c*/driver/b858-q3-audit.jsonl")):
        for line in open(f):
            try: x = json.loads(line)
            except Exception: continue
            if x.get("event") != "inference": continue
            g = x.get("guidance") or [{}]; g = g[0] if isinstance(g, list) else {}
            rows.append((x.get("session_uuid", ""), x.get("call_index", 0), g, x.get("inference_elapsed_s")))
    loaded = [l for f in glob.glob(f"{root}/c*/driver/driver-container.log") for l in open(f, errors="ignore") if '"vf_loaded"' in l]
    print(f"{root}: {len(rows)} inferences; vf_loaded: {loaded[0].strip()[:400] if loaded else 'n/a'}")
    errs = [g.get("vf_error") for _, _, g, _ in rows if "vf_error" in g]
    coll = [g.get("vf_coll") for _, _, g, _ in rows if g.get("vf_coll")]
    sv = [g.get("vf_side_veto") for _, _, g, _ in rows if g.get("vf_side_veto")]
    seq = {}; bad_lk = 0; prev_cool = {}
    for s, ci, g, _ in sorted(rows, key=lambda r: (r[0], r[1])):
        p, k = g.get("vf_pair"), float(g.get("vf_k", 1.0) or 1.0)
        ch = "." if (p == "q3" and k == 1.0) else "k" if p == "q3" else {"lk": "l", "go": "g", "ts": "t"}.get(p, "p")
        if p == "lk" and prev_cool.get(s, 0) > 0: bad_lk += 1
        prev_cool[s] = int(g.get("vf_lk_cool", 0) or 0); seq.setdefault(s, []).append(ch)
    picks = Counter(c for v in seq.values() for c in v)
    print(f"  picks {dict(picks)}; errors {len(errs)} {errs[:2]}; collision head ran in {len(coll)} inferences, vetoed {sum(c.get('vetoed', 0) for c in coll)} candidates "
          f"(max P {max([c.get('max_p', 0) for c in coll] or [0])}); side veto ran {len(sv)}, vetoed {sum(v.get('vetoed', 0) for v in sv)}; lk picked during its own cooldown: {bad_lk} (must be 0)")
    for s, v in seq.items(): print(f"  {str(s)[:8]} {''.join(v)}")

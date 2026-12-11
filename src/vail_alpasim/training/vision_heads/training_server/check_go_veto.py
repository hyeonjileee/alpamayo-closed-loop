#!/usr/bin/env python3
"""vfg2c go-veto check (10-25, D361): per driver run, inferences, picks by kind, how often the go candidate existed (vf_geo_avail) and how
often the CoC veto dropped it (vf_go_coc_veto), and the per-session pick sequence (. = Q3 kept, l = lk, g = go, t = ts, p = pair, V = go
vetoed this decision).
    python -I check_go_veto.py ROOT [ROOT ...]"""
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
            rows.append((x.get("session_uuid", ""), x.get("call_index", 0), g))
    kinds = Counter(); seq = {}
    for s, ci, g in sorted(rows, key=lambda r: (r[0], r[1])):
        p, k = g.get("vf_pair"), float(g.get("vf_k", 1.0) or 1.0)
        kd = "keep Q3" if (p == "q3" and k == 1.0) else "Q3 re-timed" if p == "q3" else p if p in ("lk", "go", "ts") else "pair"
        kinds[kd] += 1
        ch = {"keep Q3": ".", "lk": "l", "go": "g", "ts": "t", "pair": "p", "Q3 re-timed": "k"}.get(kd, "?")
        seq.setdefault(s, []).append("V" if (g.get("vf_go_coc_veto") and ch == ".") else ch)
    print(f"{root}: {len(rows)} inferences; picks {dict(kinds)}; go candidate offered {sum('go' in (g.get('vf_geo_avail') or []) for _, _, g in rows)}; "
          f"go vetoed by CoC {sum(bool(g.get('vf_go_coc_veto')) for _, _, g in rows)}; vf errors {sum('vf_error' in g for _, _, g in rows)}")
    for s, q in seq.items():
        print(f"  {str(s)[:8]} {''.join(q)}")

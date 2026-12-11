#!/usr/bin/env python3
"""Closed-loop summary of a value-function val182 run against G1 225 hyb gv5e (10-25 09:3x): mean score / passes / flips, failure kinds
(the scorer's failure_reason), outcome by lk picks per drive and by the longest lk run, and the lost / won scenes with their pick
sequences (. = Q3 kept, l = lk, g = go, t = ts, p = pair, k = Q3 re-timed, x = collision-head or agree rule had a candidate vetoed).
    python -I cl_summary.py <run dir name under <SFT_ROOT>/remote_runs>"""
import glob, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, "<HOME>/jm/SFT/sft")
import judge_metrics as jm, pcs441 as pc  # noqa: E402
name = sys.argv[1]; R = Path(f"<SFT_ROOT>/remote_runs/{name}"); roots = [R] + ([Path(str(R) + "_rerun")] if Path(str(R) + "_rerun").exists() else [])
REF = [Path(p) for p in ("<SFT_ROOT>/eval182_g1s225_gon4", "<SFT_ROOT>/eval182_g1s225_gon4_rerun", "<SFT_ROOT>/eval623_g1s225_gon5e")]
A, B = jm.scene_table(roots), jm.scene_table(REF); ra, rb = pc.rollouts_of(roots), pc.rollouts_of(REF)
common = [s for s in A.index if s in B.index]
s2c, seq = {}, {}
for root in roots:
    for d in glob.glob(f"{root}/c*/rollouts/clipgt-*/*"): s2c[d.rsplit("/", 1)[1]] = d.rsplit("/", 2)[1]
    for f in glob.glob(f"{root}/c*/driver/b858-q3-audit.jsonl"):
        for line in open(f):
            try: x = json.loads(line)
            except Exception: continue
            if x.get("event") != "inference": continue
            g = x.get("guidance") or [{}]; g = g[0] if isinstance(g, list) else {}; sc = s2c.get(x.get("session_uuid", ""))
            if sc: seq.setdefault(sc, []).append((x.get("call_index", 0), g))
def chars(s):
    out = []
    for _, g in sorted(seq.get(s, []), key=lambda r: r[0]):
        p, k = g.get("vf_pair"), float(g.get("vf_k", 1.0) or 1.0)
        out.append("." if (p == "q3" and k == 1.0) else "k" if p == "q3" else {"lk": "l", "go": "g", "ts": "t"}.get(p, "p"))
    return "".join(out)
fr = lambda rr, s: (rr.get(s) or [{}])[0].get("failure_reason") or ("pass" if (rr.get(s) or [{}])[0].get("passed") else "?")
d = np.array([float(A.loc[s, "score"]) - float(B.loc[s, "score"]) for s in common])
print(f"# {name} vs gv5e on {len(common)} scenes\n")
print(f"mean score {A.loc[common, 'score'].astype(float).mean():.4f} vs {B.loc[common, 'score'].astype(float).mean():.4f} -> {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}; "
      f"passes {int(A.loc[common, 'passed'].astype(bool).sum())} vs {int(B.loc[common, 'passed'].astype(bool).sum())}")
print("failure reasons, this run:", dict(Counter(fr(ra, s) for s in common if not bool(A.loc[s, "passed"]))), "| gv5e:", dict(Counter(fr(rb, s) for s in common if not bool(B.loc[s, "passed"]))))
picks = Counter(c for s in common for c in chars(s)); print("picks:", dict(picks), f"(switch share {1 - picks['.'] / max(sum(picks.values()), 1):.1%})")
def run_len(c):
    best = cur = 0
    for ch in c: cur = cur + 1 if ch == "l" else 0; best = max(best, cur)
    return best
print("\n| lk picks in the drive | scenes | score vs gv5e ± SE | lost / won |"); print("|---|---|---|---|")
for lo, hi in ((0, 0), (1, 2), (3, 4), (5, 6), (7, 99)):
    m = [i for i, s in enumerate(common) if lo <= chars(s).count("l") <= hi]
    if m: print(f"| {lo}{'' if lo == hi else '-' + (str(hi) if hi < 99 else 'max')} | {len(m)} | {d[m].mean():+.3f} ± {d[m].std() / np.sqrt(len(m)):.3f} | "
                f"{sum(bool(B.loc[common[i], 'passed']) and not bool(A.loc[common[i], 'passed']) for i in m)} / {sum((not bool(B.loc[common[i], 'passed'])) and bool(A.loc[common[i], 'passed']) for i in m)} |")
print(f"\nlongest lk run over all drives: {max(run_len(chars(s)) for s in common)}")
for lab, cond in (("LOST", lambda s: bool(B.loc[s, "passed"]) and not bool(A.loc[s, "passed"])), ("WON", lambda s: (not bool(B.loc[s, "passed"])) and bool(A.loc[s, "passed"]))):
    print(f"\n{lab}:")
    for s in common:
        if cond(s): print(f"  {s[7:15]} {fr(ra, s)} (gv5e {fr(rb, s)}) score {float(A.loc[s, 'score']):.2f} vs {float(B.loc[s, 'score']):.2f}  picks {chars(s)}")

#!/usr/bin/env python3
"""Oracle headroom of the geometric candidates (D328), before any value function: per decision of a G1 225 hyb gv4 drive set
(geo_outcomes.py rows: q3 x 3 k and lk / go / ts x 3 k where they exist), the cost change of the best candidate vs Q3 (k 1):
  - best of q3 x 3 k (what k alone can do) vs best of q3 x 3 k + the geometric types
  - per type where it exists: its best k vs Q3 k 1 (better / worse by > 0.01), GT lateral change, corridor exits (cexit) and overlaps
  - lk oracle picks (lk best and > 0.01 better than every q3 k) split into D329 right / wrong blocks
  - the same in the stopped / lane / turn situations (go exists; lk moves the plan > 1 m at 3.2 s; ts holds it back > 0.5 m)
    python -I geo_oracle.py <geo outcomes .parquet> [title]"""
import sys
import numpy as np, pandas as pd

D = pd.read_parquet(sys.argv[1]); title = sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]
TYPES = ("lk", "go", "ts")
q1 = D[(D.pair == "q3") & (D.k == 1.0)].set_index("key")
keys = q1.index
best = lambda typ: D[D.pair == typ].groupby("key").cost.min().reindex(keys)
arg = lambda typ: D[D.pair == typ].loc[lambda x: x.groupby("key").cost.idxmin()].set_index("key").reindex(keys)
c0 = q1.cost; bq = best("q3"); bt = {t: best(t) for t in TYPES}; at = {t: arg(t) for t in TYPES}
allbest = pd.concat([bq] + [bt[t] for t in TYPES], axis=1).min(axis=1)
print(f"# Oracle headroom of the geometric candidates ({title})")
print(f"{len(keys)} decisions of {q1.session.nunique()} drives; Q3 (k 1) mean cost {c0.mean():.4f}; corridor exits in the window {int(q1.cexit.sum()) if 'cexit' in q1 else 'n/a'}, overlaps {int(q1.coll.sum())}")
print(f"- best of q3 x 3 k: {(bq - c0).mean():+.4f} per decision; + geometric types: {(allbest - c0).mean():+.4f} "
      f"(a geometric candidate is the best and beats every q3 k by > 0.01 in {np.mean((allbest < bq - 0.01) & (allbest < c0 - 0.01)):.1%})")
sit = {"stopped": bt["go"].notna(), "lane": at["lk"].lk_shift32.fillna(0) > 1.0 if "lk_shift32" in at["lk"] else pd.Series(False, keys),
       "turn": at["ts"].ts_back32.fillna(0) > 0.5 if "ts_back32" in at["ts"] else pd.Series(False, keys)}
print("\n| type | exists | best k vs Q3 k 1 (mean) | better by > 0.01 | worse by > 0.01 | beats every q3 k by > 0.01 | GT lateral (cm) | exits Q3 -> type | overlaps Q3 -> type |")
print("|---|---|---|---|---|---|---|---|---|")
for t in TYPES:
    h = bt[t].notna()
    if not h.any(): print(f"| {t} | 0 | | | | | | | |"); continue
    d = (bt[t] - c0)[h]; a = at[t][h]
    gl = (a.gt_lat - q1.gt_lat[h]).mean() * 100 if "gt_lat" in a else np.nan
    ex = f"{int(q1.cexit[h].sum())} -> {int(a.cexit.sum())}" if "cexit" in a else "n/a"
    print(f"| {t} | {h.sum()} ({h.mean():.0%}) | {d.mean():+.4f} | {np.mean(d < -0.01):.1%} | {np.mean(d > 0.01):.1%} | {np.mean((bt[t] < bq - 0.01)[h]):.1%} | {gl:+.1f} | {ex} | {int(q1.coll[h].sum())} -> {int(a.coll.sum())} |")
lk_pick = (bt["lk"] < bq - 0.01).fillna(False)
mvd, mvh = q1.lat_move_default.abs(), q1.lat_move_human.abs()
right = int((lk_pick & (mvd > 0.5) & (mvh <= 0.5)).sum()); wrong = int((lk_pick & (mvd > 0.5) & (mvh > 0.5)).sum()); other = int(lk_pick.sum()) - right - wrong
print(f"\nD329 on the lk oracle picks ({int(lk_pick.sum())}): right blocks {right}, wrong blocks {wrong}, other (default moved <= 0.5 m or no route) {other}")
print(f"all decisions with the route: default moves > 0.5 m in {np.mean(mvd[mvd.notna()] > 0.5):.1%}, the human on that stretch in {np.mean(mvh[mvh.notna()] > 0.5):.1%}")
print("\n| situation | decisions | best q3 k vs Q3 | + geometric | geometric best by > 0.01 |")
print("|---|---|---|---|---|")
for nm, s in sit.items():
    s = s.fillna(False).astype(bool)
    if s.any(): print(f"| {nm} | {s.sum()} | {(bq - c0)[s].mean():+.4f} | {(allbest - c0)[s].mean():+.4f} | {np.mean(((allbest < bq - 0.01) & (allbest < c0 - 0.01))[s]):.1%} |")

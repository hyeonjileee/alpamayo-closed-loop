#!/usr/bin/env python3
"""Does the criterion score what the user wants? (D314). On the w05 drives (default 0.5|0.5, k 1 executed), decision ticks are grouped
by what actually happened next in that drive (per-tick metrics; the scored drive ends at the first collision):
  front     a front collision within the next 5 s          -> slower candidates should cost less
  rear      a rear-end hit within the next 5 s             -> faster candidates should cost less (the only escape, D311 memo)
  lateral   a corridor exit / offroad within the next 5 s  -> candidates the guard pulls back / staying on the path should cost less
  partial   the drive ended under 80 % progress            -> faster candidates should cost less
  normal    nothing of the above within 8 s, drive passed   -> candidates should differ little (the default is fine)
Per group: decisions, mean cost of the default, the oracle's change, and how the cost orders candidates by speed: the cost change of
the k 0.95 / 1.05 versions of the default and the correlation of cost change with the candidate's 3.2 s advance (+ = faster better).
    python -I criterion_check.py [--outcomes vf/outcomes_w05.parquet] -> RESULT_criterion_check.md"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_criterion_check.md", "w").write("\n".join(OUT) + "\n")


def events(rdir, res_fail):
    m = pd.read_parquet(f"{rdir}/metrics.parquet", columns=["name", "timestamps_us", "values"])
    p = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index(); t = p.index.values.astype(np.int64)
    def first(c):
        if c not in p: return None
        h = np.where(p[c].to_numpy() > 0)[0]; return int(t[h[0]]) if len(h) else None
    ev = {"front": None, "rear": None, "lateral": None}
    tc = first("collision_any")
    if tc is not None:
        row = p.loc[tc]; ev["front" if row.get("collision_front", 0) > 0 else "rear" if row.get("collision_rear", 0) > 0 else "side"] = tc
    lat = [x for x in (first("left_corridor_laterally") if "left_corridor" in res_fail else None, first("offroad") if "offroad" in res_fail else None) if x is not None]
    ev["lateral"] = min(lat) if lat else None
    return ev


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outcomes", default=V + "outcomes_w05.parquet"); a = ap.parse_args()
    sys.path.insert(0, "<HOME>/jm/SFT/sft"); import report_sft441 as rep
    from pathlib import Path
    O = pd.read_parquet(a.outcomes); roots = ["<SFT_ROOT>/eval441_w05", "<SFT_ROOT>/eval441_w05_rerun"]
    res = rep.results([Path(r) for r in roots]); rd = {}
    for r in roots:
        for d in glob.glob(f"{r}/c*/rollouts/*/*/metrics.parquet"): rd[os.path.basename(os.path.dirname(d))] = os.path.dirname(d)
    sc = {}
    for d in rd.values():
        s = Path(d).parent.name
        if s in res: sc[os.path.basename(d)] = (s, res[s])
    D = O.pivot_table(index=["session", "t0_us"], columns=["pair", "k"], values="cost")
    ADV = O.pivot_table(index=["session", "t0_us"], columns=["pair", "k"], values="adv")
    base = D[("0.5|0.5", 1.0)]; dD = D.sub(base, axis=0); dA = ADV.sub(ADV[("0.5|0.5", 1.0)], axis=0)
    grp = []
    for (sess, t0) in D.index:
        if sess not in rd or sess not in sc: grp.append("unknown"); continue
        scene, r = sc[sess]; ev = events(rd[sess], str(r.get("failure_reason") or "")); g = "normal"
        for name in ("front", "rear", "lateral"):
            if ev[name] is not None and 0 < (ev[name] - t0) / 1e6 <= 5.0: g = name
        if g == "normal":
            near = [x for x in ev.values() if x is not None and 0 < (x - t0) / 1e6 <= 8.0]
            if near: g = "near event (5-8 s)"
            elif bool(r.get("passed")) and float(r.get("score") or 0) < 0.999: g = "partial"
            elif not bool(r.get("passed")): g = "failed later"
        grp.append(g)
    grp = np.array(grp)
    say("# Criterion check on the w05 drives (D314): does the cost prefer what the goal asks for?")
    say(f"{len(D)} decisions; cost = expected scene-score loss of the candidate (guard applied); change vs the default 0.5|0.5 k 1 (< 0 = better)")
    say(); say("| what happened next | decisions | default cost | oracle change (all) | default at k 0.95 | default at k 1.05 | corr(cost change, 3.2 s advance) | best candidate faster / slower than default |")
    say("|---|---|---|---|---|---|---|---|")
    for g in ("front", "rear", "lateral", "partial", "near event (5-8 s)", "failed later", "normal"):
        m = grp == g
        if not m.any(): continue
        x = dD[m]; adv = dA[m]; best = x.values.argmin(1); r_ = np.arange(len(x)); ba = adv.values[r_, best]
        cc = np.corrcoef(x.values.ravel(), adv.values.ravel())[0, 1] if x.values.std() > 0 else np.nan
        say(f"| {g} | {m.sum()} | {base[m].mean():.4f} | {x.min(1).mean():+.4f} | {x[('0.5|0.5', 0.95)].mean():+.4f} | {x[('0.5|0.5', 1.05)].mean():+.4f} | {cc:+.2f} | "
            f"{np.mean(ba > 0.05):.0%} / {np.mean(ba < -0.05):.0%} |")
    say(); say("corr < 0: candidates that get further in 3.2 s cost less (faster preferred); > 0: slower preferred.")
    # how often a predicted overlap of the executed plan (0.5|0.5, k 1) was a real collision within 3.6 s (P_OVERLAP in cand_outcomes.py)
    E = O[(O.pair == "0.5|0.5") & (O.k == 1.0)]; first = {}
    for s in E.session.unique():
        if s not in rd: continue
        m = pd.read_parquet(f"{rd[s]}/metrics.parquet", columns=["name", "timestamps_us", "values"])
        p = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="max").sort_index(); h = np.where(p["collision_any"].to_numpy() > 0)[0]
        first[s] = int(p.index.values[h[0]]) if len(h) else None
    real = np.array([first.get(s) is not None and 0 < (first[s] - t) / 1e6 <= 3.6 for s, t in zip(E.session, E.t0_us)]); pred = E.coll.to_numpy() == 1
    say(); say(f"Overlaps of the executed plan vs real collisions within 3.6 s ({len(E)} decisions): predicted {pred.sum()}, real {real.sum()}, both {(pred & real).sum()}")
    for k in ("rear", "front", "side"):
        mk = pred & (E.coll_kind.to_numpy() == k)
        say(f"- {k}: {mk.sum()} predicted, {(mk & real).sum()} real ({(mk & real).sum() / max(mk.sum(), 1):.0%})")


if __name__ == "__main__":
    main()

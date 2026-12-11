#!/usr/bin/env python3
"""Deeper open-loop checks of vfg2b_cd0's picks (B_R3 out-of-fold, Pareto m0.01, no cooldown) on g2, after drive_analysis_g2.py: (A) where lk's collision rise comes from (kind of the new overlaps, k, side);
(B) go by CoC type and by the true lead gap / speed (a stopped lead at a red light can still call for go up to it);
(C) flip-flops without cooldown (pick A-B-A, sideways sign changes of consecutive lk picks); (D) k of the picks; (E) gcol vs b1.
    python -I drive_deep_g2.py      -> RESULT_drive_deep_vfg2b.md"""
import re, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_features as F  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_drive_deep_vfg2b.md", "w").write("\n".join(OUT) + "\n")


def ms(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return f"{x.mean():+.4f} ± {x.std() / np.sqrt(max(len(x), 1)):.4f}" if len(x) else "-"


def main():
    d, keys, cols, jd, D, GD = H3.data("g2", ["geo_gcol.parquet", "geo_b1.parquet"]); n = len(D); r = np.arange(n); avail = d["avail"]
    z = np.load(V + "oof3_g2_B_R3.npz", allow_pickle=True); oof, S = z["oof"], list(z["S"])
    pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
    p = np.where((pc < 0) & (pg <= 0), pc, np.inf); q = np.full_like(p, np.inf); q[:, S] = p[:, S]; q[~avail] = np.inf; q[:, jd] = 0.0
    j = q.argmin(1); j[q.min(1) > -0.01] = jd; sw = j != jd
    typ = np.array([cols[x][0] for x in j]); kk = np.array([float(cols[x][1]) for x in j])
    kind = np.where(~sw, "keep Q3", np.where(np.isin(typ, ["lk", "go", "ts"]), typ, np.where(typ == "q3", "Q3 re-timed", "pair")))
    dC = D[r, j]; dG = GD[r, j]
    gy = d["G"][:, :, F.GEO.index(32), 1]; dgy = gy[r, j] - gy[:, jd]
    O = pd.concat([pd.read_parquet(V + "outcomes_g2.parquet"), pd.read_parquet(V + "geo_g2.parquet")], ignore_index=True)
    O["k"] = O.k.astype(float); O = O.drop_duplicates(["key", "pair", "k"]).set_index(["key", "pair", "k"]); kl = list(d["L"].key)
    def col(name, cc):
        idx = pd.MultiIndex.from_tuples([(kl[i], cols[cc[i]][0], float(cols[cc[i]][1])) for i in range(n)])
        return O[name].reindex(idx).to_numpy(object if name == "coll_kind" else float)
    jq = np.full(n, jd)
    ck_q, ck_p = col("coll_kind", jq), col("coll_kind", j); co_q, co_p = col("coll", jq), col("coll", j)
    vgt_q, lag_q = col("v_gt", jq), col("lag", jq); adv_q, adv_p = col("adv", jq), col("adv", j)
    R = pd.read_parquet(V + "rows_g2.parquet").set_index("key").reindex(kl); coc = R.coc.fillna("").to_numpy(str)
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet").assign(set=s) for s in ("gcol", "b1")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    tnum = lambda c: TR[c].to_numpy(float)
    fgap, fspd, ego_v = tnum("front_gap"), tnum("front_speed"), tnum("ego_speed"); setn = TR["set"].to_numpy(object)
    mv_h = np.nan_to_num(d["mv"]["lat_move_human"]); st = np.asarray(d["sit"]["stopped"], bool)
    lk, go = kind == "lk", kind == "go"

    say("# vfg2b_cd0 open loop, deeper checks (g2 out-of-fold picks)")
    # (A) lk collisions
    say("\n## A. lk: where the collision rise comes from")
    new = sw & (co_q == 0) & (co_p == 1); gone = sw & (co_q == 1) & (co_p == 0)
    say(f"lk picks {lk.sum()}: new overlaps (Q3 none, pick overlaps within 3.2 s) {np.sum(new & lk)}, removed (Q3 overlaps, pick none) {np.sum(gone & lk)}")
    for kd in ("front", "rear", "side"):
        say(f"- {kd}: new {np.sum(new & lk & (ck_p == kd))}, removed {np.sum(gone & lk & (ck_q == kd))}")
    say("\n| lk with k | picks | realized ± SE | GT (m) | new overlaps front / rear / side | removed | ahead at 3.2 s vs Q3 (m) |"); say("|---|---|---|---|---|---|---|")
    for k_ in (0.95, 1.0, 1.05):
        m = lk & (kk == k_)
        say(f"| {k_} | {m.sum()} | {ms(dC[m])} | {ms(dG[m])} | " + " / ".join(str(np.sum(new & m & (ck_p == kd))) for kd in ("front", "rear", "side")) +
            f" | {np.sum(gone & m)} | {np.nanmean((adv_p - adv_q)[m]):+.2f} |")
    hm_lc = np.abs(mv_h) > 1.0
    say(f"\nlk when the human moves sideways > 1 m: {np.sum(lk & hm_lc)} picks, new overlaps {np.sum(new & lk & hm_lc)} (side {np.sum(new & lk & hm_lc & (ck_p == 'side'))}), realized {ms(dC[lk & hm_lc])}; "
        f"human stays in lane: {np.sum(lk & ~hm_lc)} picks, new overlaps {np.sum(new & lk & ~hm_lc)}, realized {ms(dC[lk & ~hm_lc])}")
    lane_coc = np.array([bool(re.search(r"lane change|change (one )?lanes?|change lane", c, re.I)) for c in coc])
    nudge_coc = np.array([bool(re.search(r"nudge", c, re.I)) for c in coc])
    for nm, m in (("CoC says change lane", lane_coc), ("CoC says nudge", nudge_coc), ("other CoC", ~lane_coc & ~nudge_coc)):
        for hn, hmm in (("human moves > 1 m", hm_lc), ("human stays", ~hm_lc)):
            x = lk & m & hmm
            say(f"- lk, {nm}, {hn}: {x.sum()} picks, realized {ms(dC[x])}, GT {ms(dG[x])}, new overlaps {np.sum(new & x)}")
    # (B) go
    say("\n## B. go: CoC type, true lead gap and speed")
    hg = st & ((np.nan_to_num(vgt_q) > 1.0) | (np.nan_to_num(lag_q) < -2.0)); hs = st & ~hg
    cats = [("red light", r"red (traffic )?light|traffic light|signal"), ("yield / cross traffic / pedestrian", r"yield|cross|pedestrian"),
            ("stopped lead / keep distance / queue", r"lead|stopped|queue|ahead"), ("other", None)]
    cat = np.full(n, "other", object); usedc = np.zeros(n, bool)
    for nm, rx in cats[:-1]:
        m = np.array([bool(re.search(rx, c, re.I)) for c in coc]) & ~usedc; cat[m] = nm; usedc |= m
    say("| CoC when stopped | stopped decisions | human goes | go picked when human goes (realized) | human stands | go picked when human stands (realized) |"); say("|---|---|---|---|---|---|")
    for nm, _ in cats:
        m = st & (cat == nm)
        say(f"| {nm} | {m.sum()} | {np.sum(m & hg)} | {np.sum(m & hg & go)} ({ms(dC[m & hg & go])}) | {np.sum(m & hs)} | {np.sum(m & hs & go)} ({ms(dC[m & hs & go])}) |")
    say("\nTrue lead (truth tracks) at stopped decisions:")
    say("| lead | stopped decisions | human goes | go picked: human goes / stands | realized when picked: human goes / stands |"); say("|---|---|---|---|---|")
    lead_bins = [("no lead within 30 m", ~(fgap < 30)), ("moving lead (> 0.5 m/s) < 30 m", (fgap < 30) & (fspd >= 0.5)),
                 ("stopped lead < 8 m", (fgap < 8) & (fspd < 0.5)), ("stopped lead 8-15 m", (fgap >= 8) & (fgap < 15) & (fspd < 0.5)), ("stopped lead 15-30 m", (fgap >= 15) & (fgap < 30) & (fspd < 0.5))]
    for nm, m in lead_bins:
        m = st & m
        say(f"| {nm} | {m.sum()} | {np.sum(m & hg)} | {np.sum(m & hg & go)} / {np.sum(m & hs & go)} | {ms(dC[m & hg & go])} / {ms(dC[m & hs & go])} |")
    gov = np.array([i for i, c in enumerate(cols) if c[0] == "go"])
    best_go = np.where(avail[:, gov], D[:, gov], np.inf).min(1)
    for nm, m in lead_bins:
        m = st & m & np.isfinite(best_go)
        say(f"- {nm}: go available in {m.sum()}; the best go is truly better than Q3 by > 0.005 in {np.sum(m & (best_go < -0.005))} "
            f"(human goes {np.sum(m & hg & (best_go < -0.005))}), worse by > 0.005 in {np.sum(m & (best_go > 0.005))}")
    newg = new & go
    say(f"\ngo picks {go.sum()}: new overlaps {newg.sum()} (front {np.sum(newg & (ck_p == 'front'))}, rear {np.sum(newg & (ck_p == 'rear'))}, side {np.sum(newg & (ck_p == 'side'))}), removed {np.sum(gone & go)}")
    # (C) flip-flops
    say("\n## C. No cooldown: flip-flops")
    order = np.lexsort((d["t0"], d["sess"])); s_ = d["sess"][order]; same = np.r_[False, s_[1:] == s_[:-1]]
    k_o, sw_o, dgy_o = kind[order], sw[order], dgy[order]
    aba = sum(1 for i in range(2, len(order)) if same[i] and same[i - 1] and sw_o[i] and not sw_o[i - 1] and sw_o[i - 2])
    lkflip = sum(1 for i in range(1, len(order)) if same[i] and k_o[i] == "lk" and k_o[i - 1] == "lk" and abs(dgy_o[i]) > 0.3 and abs(dgy_o[i - 1]) > 0.3 and np.sign(dgy_o[i]) != np.sign(dgy_o[i - 1]))
    lkpairs = sum(1 for i in range(1, len(order)) if same[i] and k_o[i] == "lk" and k_o[i - 1] == "lk")
    say(f"- switch / keep / switch at three decisions in a row: {aba} times ({aba / max(sw.sum(), 1):.0%} of switches)")
    say(f"- consecutive lk picks {lkpairs}; sideways direction (> 0.3 m each) reverses between them {lkflip} times")
    runs, cur = [], 0
    for i in range(len(order)):
        if not same[i]:
            if cur: runs.append(cur)
            cur = 0
        if sw_o[i]: cur += 1
        else:
            if cur: runs.append(cur)
            cur = 0
    if cur: runs.append(cur)
    runs = np.array(runs)
    say(f"- runs of consecutive switches: {len(runs)}, median length {np.median(runs):.0f}, 90th pct {np.percentile(runs, 90):.0f}, longest {runs.max()}")
    # (D) k
    say("\n## D. k of the picks")
    say("| k | picks | realized ± SE | ahead at 3.2 s vs Q3 (m) | p_front | p_rear | new overlaps front / rear |"); say("|---|---|---|---|---|---|---|")
    pf = d["comp"]["p_front"][r, j] - d["comp"]["p_front"][r, jd]; pr_ = d["comp"]["p_rear"][r, j] - d["comp"]["p_rear"][r, jd]
    for k_ in (0.95, 1.0, 1.05):
        m = sw & (kk == k_)
        say(f"| {k_} | {m.sum()} | {ms(dC[m])} | {np.nanmean((adv_p - adv_q)[m]):+.2f} | {np.nanmean(pf[m]):+.4f} | {np.nanmean(pr_[m]):+.4f} | {np.sum(new & m & (ck_p == 'front'))} / {np.sum(new & m & (ck_p == 'rear'))} |")
    # (E) sets
    say("\n## E. gcol vs b1")
    for s__ in ("gcol", "b1"):
        m = setn == s__
        say(f"- {s__}: {m.sum()} decisions, changed {sw[m].mean():.1%}, realized {ms(dC[m])}, GT {ms(dG[m])}; lk {np.sum(m & lk)} ({ms(dC[m & lk])}), go {np.sum(m & go)} ({ms(dC[m & go])})")
    say(f"(side-lane truth exists only for b1: the 'side lane occupied' rows of RESULT_drive_analysis_vfg2b.md cover b1 decisions only)")


if __name__ == "__main__":
    main()

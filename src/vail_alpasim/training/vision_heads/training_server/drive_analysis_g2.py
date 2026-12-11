#!/usr/bin/env python3
"""Open-loop driving analysis of vfg2b_cd0's value function (B_R3: Q3 default + pairs x k + lk / go / ts, MLP 128/64, Pareto margin 0.01,
no cooldown) on g2 (9,343 decisions of gcol + b1), with its OUT-OF-FOLD picks.
Realized outcomes are the offline candidate labels (cand_outcomes.py / geo_outcomes.py: each candidate plan driven 3.2 s against the logged
actors and the human path; cost = expected scene-score loss with components p_front / p_rear / p_lat / p_partial; gt = distance to the
human path). Everything is relative to the Q3 plan of the same decision. Writes RESULT_drive_analysis_vfg2b.md.
    python -I drive_analysis_g2.py"""
import re, sys
import numpy as np, pandas as pd
V = "<SFT_ROOT>/analysis/qsel/gate/vf/"; sys.path.insert(0, V)
import vf_heads_test3 as H3, vf_features as F  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s); open(V + "RESULT_drive_analysis_vfg2b.md", "w").write("\n".join(OUT) + "\n")


def ms(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return f"{x.mean():+.4f} ± {x.std() / np.sqrt(max(len(x), 1)):.4f}" if len(x) else "-"


def main():
    d, keys, cols, jd, D, GD = H3.data("g2", ["geo_gcol.parquet", "geo_b1.parquet"]); n = len(D); r = np.arange(n); avail = d["avail"]
    z = np.load(V + "oof3_g2_B_R3.npz", allow_pickle=True); oof, S = z["oof"], list(z["S"])
    pc, pg = oof[..., 0] - oof[:, [jd], 0], oof[..., 1] - oof[:, [jd], 1]
    p = np.where((pc < 0) & (pg <= 0), pc, np.inf); q = np.full_like(p, np.inf); q[:, S] = p[:, S]; q[~avail] = np.inf; q[:, jd] = 0.0
    j = q.argmin(1); j[q.min(1) > -0.01] = jd; sw = j != jd
    typ = np.array([cols[x][0] for x in j]); kk = np.array([cols[x][1] for x in j])
    kind = np.where(~sw, "keep Q3", np.where(np.isin(typ, ["lk", "go", "ts"]), typ, np.where(typ == "q3", "Q3 re-timed", "pair")))
    comp = {c: d["comp"][c] for c in d["comp"]}
    dC = D[r, j]; dG = GD[r, j]; dc = {c: comp[c][r, j] - comp[c][r, jd] for c in comp}
    gx, gy = d["G"][:, :, F.GEO.index(32), 0], d["G"][:, :, F.GEO.index(32), 1]
    dgy = gy[r, j] - gy[:, jd]; dgx = gx[r, j] - gx[:, jd]
    # extra outcome columns for the picked and the Q3 candidate (p_side, corridor exit, lag, human speed, gaps)
    O = pd.concat([pd.read_parquet(V + "outcomes_g2.parquet"), pd.read_parquet(V + "geo_g2.parquet")], ignore_index=True)
    O["k"] = O.k.astype(float); O = O.drop_duplicates(["key", "pair", "k"]).set_index(["key", "pair", "k"])
    kl = list(d["L"].key)
    def col(name, cc):
        idx = pd.MultiIndex.from_tuples([(kl[i], cols[cc[i]][0], float(cols[cc[i]][1])) for i in range(n)])
        return O[name].reindex(idx).to_numpy(float) if name in O else np.full(n, np.nan)
    jq = np.full(n, jd)
    cex_q, cex_p = col("cexit", jq), col("cexit", j); side_q, side_p = col("p_side", jq), col("p_side", j)
    lag_q, vgt_q = col("lag", jq), col("v_gt", jq); lead_q = col("lead_gap", jq)
    R = pd.read_parquet(V + "rows_g2.parquet").set_index("key").reindex(kl); coc = R.coc.fillna("").to_numpy(str); nav = R.nav_text.fillna("").to_numpy(str)
    TR = pd.concat([pd.read_parquet(f"<SFT_ROOT>/vf_frames/{s}/truth.parquet") for s in ("gcol", "b1")]).drop_duplicates(["session", "t"]).set_index(["session", "t"]).reindex(keys)
    tnum = lambda c: TR[c].to_numpy(float)
    lead_in, rear_in = tnum("front_gap") < 30, tnum("rear_gap") < 30
    lo, ro = np.abs(tnum("left_dx")) < 10, np.abs(tnum("right_dx")) < 10
    lat_coc = np.array([bool(re.search(r"lane change|change (one )?lane|nudge|merge", c, re.I)) for c in coc])
    stop_coc = np.array([bool(re.search(r"\bstop|yield|wait", c, re.I)) for c in coc])
    sit = d["sit"]; mv_h, mv_d = d["mv"]["lat_move_human"], d["mv"]["lat_move_default"]

    say("# vfg2b_cd0 open-loop driving analysis (g2, out-of-fold picks)")
    say(f"\n{n} decisions in {len(set(d['scene']))} scenes. The value function changed the Q3 plan in {sw.mean():.1%} of decisions "
        f"(Pareto, margin 0.01, no cooldown). All numbers below are vs the Q3 plan of the same decision; realized cost = expected scene-score loss "
        f"(lower is better), GT = distance to the human path (lower is closer).")
    say("\n## 1. What it picks")
    say("| pick | decisions | share | realized cost change ± SE | harmful (> +0.005) | helpful (< -0.005) | GT change (m) | sideways at 3.2 s (m) | ahead at 3.2 s (m) |")
    say("|---|---|---|---|---|---|---|---|---|")
    for kd in ("keep Q3", "lk", "go", "ts", "Q3 re-timed", "pair"):
        m = kind == kd
        if not m.any(): continue
        say(f"| {kd} | {m.sum()} | {m.mean():.1%} | {ms(dC[m])} | {np.mean(dC[m] > 0.005):.0%} | {np.mean(dC[m] < -0.005):.0%} | {ms(dG[m])} | "
            f"{np.nanmean(np.abs(dgy[m])):.2f} | {np.nanmean(dgx[m]):+.2f} |")
    say(f"\nk of the picks: " + ", ".join(f"{k_} {np.sum(sw & (kk == k_))}" for k_ in (0.95, 1.0, 1.05)) + "; pairs picked: " +
        ", ".join(f"{p_} {np.sum((typ == p_) & sw)}" for p_ in sorted(set(typ[sw & (kind == 'pair')]))))
    say(f"Total realized change over all decisions {ms(dC)} (= the -0.0049 of the variant table); from lk {dC[kind == 'lk'].sum() / n:+.5f}, go {dC[kind == 'go'].sum() / n:+.5f}, "
        f"ts {dC[kind == 'ts'].sum() / n:+.5f}, pairs {dC[kind == 'pair'].sum() / n:+.5f}, Q3 re-timed {dC[kind == 'Q3 re-timed'].sum() / n:+.5f}")
    say("\nRisk components of the picks (mean change vs Q3; negative = less risk): " + "; ".join(
        f"{kd}: " + ", ".join(f"{c} {np.nanmean(dc[c][kind == kd]):+.4f}" for c in ("p_front", "p_rear", "p_lat", "p_partial", "coll")) for kd in ("lk", "go", "ts", "pair") if (kind == kd).any()))

    say("\n## 2. By situation")
    situ = [("stopped (go exists)", sit["stopped"]), ("plan off the route lane (lk shifts > 1 m)", sit["lane"]), ("turn ahead (ts cuts > 0.5 m)", sit["turn"]),
            ("CoC: lane change / nudge / merge", lat_coc), ("CoC: stop / yield / wait", stop_coc), ("lead within 30 m", lead_in), ("follower within 30 m", rear_in),
            ("side lane occupied (10 m)", lo | ro), ("human moves sideways > 1 m in 3.2 s", np.abs(np.nan_to_num(mv_h)) > 1.0), ("everything else", None)]
    say("| situation | decisions | changed | lk / go / ts / pair / re-timed | realized change ± SE (all decisions) | GT change (all) |")
    say("|---|---|---|---|---|---|")
    used = np.zeros(n, bool)
    for nm, m in situ:
        m = (~used) if m is None else np.asarray(m, bool); used |= m
        cnt = " / ".join(str(np.sum(m & (kind == kd))) for kd in ("lk", "go", "ts", "pair", "Q3 re-timed"))
        say(f"| {nm} | {m.sum()} | {sw[m].mean():.0%} | {cnt} | {ms(dC[m])} | {ms(dG[m])} |")

    say("\n## 3. Intent checks")
    # lk: drift / corridor exits / lane changes
    lk = kind == "lk"
    say("\n**lk (lane keep: meant to stop drifting out of the lane / lateral exits)**")
    ex = cex_q == 1
    say(f"- Q3 plan leaves the corridor within 3.2 s in {ex.sum()} decisions; the VF picked lk in {np.sum(ex & lk)} of them; the picked plan stays inside in "
        f"{np.sum(ex & sw & (cex_p == 0))} of the {np.sum(ex & sw)} changed ones (lk {np.sum(ex & lk & (cex_p == 0))}). Exits the pick creates where Q3 stayed inside: {np.sum((cex_q == 0) & (cex_p == 1))}.")
    say(f"- lk picks move the 3.2 s point {np.nanmean(np.abs(dgy[lk])):.2f} m sideways on average; GT distance {ms(dG[lk])} m; p_lat {np.nanmean(dc['p_lat'][lk]):+.4f}.")
    hm = np.abs(np.nan_to_num(mv_h)) > 1.0
    good = lk & hm & (dG < -0.1); bad = lk & hm & (dG > 0.1)
    say(f"- When the human himself moves sideways > 1 m (lane change / avoid): lk picked {np.sum(lk & hm)} times; closer to the human {good.sum()}, "
        f"farther {bad.sum()} (the D329/D333 'wrong block' check: right {good.sum()} vs wrong {bad.sum()}); realized {ms(dC[lk & hm])}.")
    tow = (lo & (dgy > 0.3)) | (ro & (dgy < -0.3))
    say(f"- Toward a truly occupied side lane (10 m) by > 0.3 m: lk {np.sum(lk & tow)}, pairs {np.sum((kind == 'pair') & tow)}, all picks {np.sum(sw & tow)} "
        f"(realized {ms(dC[sw & tow])}; p_side change {np.nanmean((side_p - side_q)[sw & tow]):+.4f}).")
    # go
    go = kind == "go"; st = np.asarray(sit["stopped"], bool)
    hg = st & ((np.nan_to_num(vgt_q) > 1.0) | (np.nan_to_num(lag_q) < -2.0)); hs = st & ~hg
    stand = st & (tnum("front_gap") < 10) & (tnum("front_speed") < 0.5)
    say("\n**go (start: meant to fix 'stands still while the human drives off')**")
    say(f"- Stopped decisions {st.sum()}: the human is moving / far ahead in {hg.sum()}, the human also stands in {hs.sum()}.")
    say(f"- go picked: {np.sum(go & hg)} of {hg.sum()} when the human goes ({np.mean(go[hg]):.0%}), {np.sum(go & hs)} of {hs.sum()} when the human stands ({np.mean(go[hs]):.0%}).")
    say(f"- Realized when picked: human goes {ms(dC[go & hg])} (p_partial {np.nanmean(dc['p_partial'][go & hg]):+.4f}, p_rear {np.nanmean(dc['p_rear'][go & hg]):+.4f}); "
        f"human stands {ms(dC[go & hs])} (p_front {np.nanmean(dc['p_front'][go & hs]):+.4f}).")
    say(f"- Lead standing within 10 m: {stand.sum()} decisions, go picked {np.sum(go & stand)} (realized {ms(dC[go & stand])}). "
        f"Missed starts (human goes, go available and truly better by > 0.005, not picked): {np.sum(hg & ~go & (np.nanmin(np.where(avail[:, [i for i, c in enumerate(cols) if c[0] == 'go']], D[:, [i for i, c in enumerate(cols) if c[0] == 'go']], np.inf), 1) < -0.005))}.")
    # ts
    ts = kind == "ts"; tu = np.asarray(sit["turn"], bool)
    say("\n**ts (turn slow: meant for running into turns too fast)**")
    say(f"- Turn decisions {tu.sum()}: ts picked {np.sum(ts & tu)} ({np.mean(ts[tu]):.0%}); realized {ms(dC[ts])}; p_lat {np.nanmean(dc['p_lat'][ts]):+.4f}; "
        f"ahead at 3.2 s {np.nanmean(dgx[ts]):+.2f} m. The guard v5e turn-follow (not the VF) is what bends no-turn plans into the turn.")
    # pairs during lateral manoeuvres (the vfg1p failure mode)
    pr = kind == "pair"
    say("\n**pair switches during lateral CoCs (vfg1p's 3 lateral exits came from these)**")
    say(f"- Pair picks {pr.sum()}; during lane change / nudge / merge CoCs {np.sum(pr & lat_coc)} (realized {ms(dC[pr & lat_coc])}, p_lat {np.nanmean(dc['p_lat'][pr & lat_coc]):+.4f}); "
        f"other {np.sum(pr & ~lat_coc)} (realized {ms(dC[pr & ~lat_coc])}).")
    say(f"- Any pick during lateral CoCs: {np.sum(sw & lat_coc)} of {lat_coc.sum()} ({np.mean(sw[lat_coc]):.0%}); realized {ms(dC[sw & lat_coc])}; corridor exits created {np.sum(lat_coc & (cex_q == 0) & (cex_p == 1))}.")
    # Pareto / calibration
    say("\n**Pareto rule and calibration (predicted vs realized for the picks)**")
    ppc, ppg = pc[r, j], pg[r, j]
    for lo_, hi_ in ((-1, -0.05), (-0.05, -0.03), (-0.03, -0.02), (-0.02, -0.01)):
        m = sw & (ppc > lo_) & (ppc <= hi_)
        say(f"- predicted {lo_:+.2f} .. {hi_:+.2f}: {m.sum()} picks, predicted mean {np.mean(ppc[m]) if m.any() else np.nan:+.4f}, realized {ms(dC[m])}")
    blocked = (q.min(1) > -0.01) & (np.where(np.isfinite(pc), pc, 0)[:, S].min(1) < -0.01)
    say(f"- Decisions where some candidate was predicted cheaper by > 0.01 but Pareto kept Q3 (its GT head predicted farther from the human): {blocked.sum()}; "
        f"the best-predicted one would have realized {ms(D[r, np.where(np.isfinite(pc), pc, 0).argmin(1)][blocked])} there.")
    # consecutive switches (no cooldown)
    order = np.lexsort((d["t0"], d["sess"])); prev_sw = np.zeros(n, bool); ps = None; pv = False
    for i in order:
        if d["sess"][i] == ps: prev_sw[i] = pv
        ps, pv = d["sess"][i], sw[i]
    say("\n**no cooldown: consecutive switches**")
    say(f"- {np.mean(prev_sw[sw]):.0%} of the switches follow a switch at the previous decision; realized first switch {ms(dC[sw & ~prev_sw])}, consecutive {ms(dC[sw & prev_sw])}.")

    say("\n## 4. Largest single effects (open loop)")
    say("| | scene | t (s) | pick | realized | GT (m) | CoC | situation |"); say("|---|---|---|---|---|---|---|---|")
    t_rel = {}
    for s_ in set(d["sess"]): t_rel[s_] = d["t0"][d["sess"] == s_].min()
    for lab, idx in (("worst", np.argsort(-np.where(sw, dC, -np.inf))[:8]), ("best", np.argsort(np.where(sw, dC, np.inf))[:8])):
        for i in idx:
            tags = [nm.split(" (")[0] for nm, m in situ[:-1] if np.asarray(m, bool)[i]]
            say(f"| {lab} | {d['scene'][i][7:15]} | {(d['t0'][i] - t_rel[d['sess'][i]]) / 1e6:.1f} | {cols[j[i]][0]} k{cols[j[i]][1]} | {dC[i]:+.3f} | {dG[i]:+.2f} | {coc[i][:60]} | {', '.join(tags)[:70]} |")


if __name__ == "__main__":
    main()

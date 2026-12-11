#!/usr/bin/env python3
"""SFT manifests for the longitudinal phase test (D153, SFT session 10-14).

Inputs
  <SFT_ROOT>/pipeline/lon_features.parquet   human future-speed situation of every SFT moment (sft/lon_features.py)
  <SFT_ROOT>/eval/p4b_loncand.w*.parquet     P4b open-loop plans on 1,200 train moments per situation (run_lon_measure.sh)
  <SFT_ROOT>/manifest.parquet, scenes/exclude_from_training.txt (test40 + Longtail local test, 125 scenes)

Measured fact behind the design (1,000 validation moments, 10-14 15:2x; 3 s plan - human, + = plan ahead): P4b starts
late (GO -1.71 m), accelerates late (ACCEL -0.92 m), and slows late (SLOW +0.66, STOP +0.30, LEAD +0.21 m); it is right
when the human waits (HOLD +0.08) or cruises (PLAIN -0.00). Its speed under-reacts in BOTH directions.

lon_h (treatment): half the draws from "event" moments, half from plain driving.
  event  measured moments of HOLD / GO / STOP / SLOW / LEAD / ACCEL / ROLL / MACC; delta = human - plan at 3 s
         (= -lon_3s, + = the human is ahead, i.e. the row teaches "faster")
         - standstill block (30 % of the event draws, D157; 40 % before): GO 15 % and HOLD 15 %. HOLD is the contrast of
           GO: same standstill, opposite answer. If the model can only learn "start sooner from standstill" it is
           pulled back by HOLD rows.
         - moving block (70 %): ROLL + ACCEL + MACC ("faster", 36 %) against STOP + SLOW + LEAD ("slower", 34 %),
           balanced per speed band (below). A net push would move the global speed knob (P5b/P5c2).
         - within a group: weight ~ clip(|delta|, 0.3, 3.0) m: more draws where P4b is more wrong, never zero (a row
           P4b already gets right still shows the situation), never dominated by outliers
         - no scene above 1 % of the event weight (no memorising a few scenes)
         - keep_accel = 0: the row's speed is learned from the human; its steering is held to P4b (keep)
  plain  PLAIN moments, uniform; keep_accel = 1: speed and steering both held to P4b, and the human speed label too
  lateral filter: only moments whose P4b plan stays within 0.5 m of the human PATH over 3 s
         (eval_openloop pathdev_3s: distance to the path, not to the time-aligned point, so lateness is not counted)
  CoC filter (D155, design review 10-14 18:02): the model's OWN CoC (stored; the frozen VLM regenerates it, and training and
         the measurement both condition on it) must not contradict the human's action. P4b follows its CoC: on the
         validation moments GO with a "stop/yield" CoC is -3.42 m (n 5) vs -1.91 m with "accelerate" (n 8), ACCEL with
         "stop/yield" -3.29 m (n 6) vs +0.04 m with "accelerate" (n 22). Those rows are CoC errors, not speed errors;
         teaching the human's speed there teaches "start / speed up although my CoC says stop or yield" (and the
         hardness weight would put the most draws on exactly them). Dropped: GO / ACCEL rows whose CoC says
         stop / yield / wait / slow; HOLD / STOP / SLOW / LEAD rows whose CoC says accelerate / resume; PLAIN rows whose
         CoC says stop / yield / wait (the human keeps going against it).
  push balance, how it is measured (same review): the speed shift a band's loss settles at if the model could not tell
         the band's rows apart = 1.25 sum(w d) / sum(w c), c = 1.25 for a row taught from the human only and
         1.25 + keep weight (x5 boosted below 7 km/h / turns) for a row whose speed is also held to P4b (event anchors and
         plain rows). The first version balanced sum(w d) = 0 over event rows only; at standstill that cut GO to 0.36x
         (stand-in run: GO 4.9 % of the draws instead of 10 %) although the boosted HOLD anchors already hold the
         standstill speed. Now: balance toward zero changing a side by at most x1.5, then shrink the dominant side only
         until the effective shift is <= CAP_PUSH.
  new groups (D157, 10-14 20:0x): ROLL (crawling 2-7 km/h, then +1.5 m/s in 3 s) and MACC (moving, +1 m/s in 3 s) were
         inside PLAIN, where the speed is held to P4b. In closed loop the lag mostly starts there (P4b 441 partial
         passes: 42 of 44 fall > 2 m behind, onset at 2-30 km/h with the human speeding up or steady, none from a
         standstill start; <SFT_ROOT>/analysis/lon_onset/) and P4b is late there open-loop (pilot_val ROLL -2.05 m,
         MACC -1.03 m at 3 s). Both are "faster" groups (CoC filter, push balance).
lon_r (control): every train moment with the standard SFT weights (and the trainer's acceleration balance); same
  keep_accel rule (event-group rows 0, plain 1). lon_h - lon_r = the effect of the data composition alone.

    python build_lon_manifest.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

M = Path("<SFT_ROOT>/dagger/manifest")
EV = ["HOLD", "GO", "STOP", "SLOW", "LEAD", "ACCEL", "ROLL", "MACC"]
KEY = ["scene_id", "t0_us"]
CAP_SCENE = 0.01
LAT_OK = 0.5           # P4b's plan must stay within this of the human path over the first 3 s (path distance, m)
ANCHOR_M = 0.3          # |human - P4b plan| at 3 s below this: P4b is already right, the row's speed is held (keep)
CAP_PUSH = 0.3          # largest allowed net push per human-speed band after balancing (m at 3 s)
# of the event draws (D157): standstill 30 % (GO / HOLD contrast), moving "faster" 36 % (ROLL / ACCEL / MACC),
# moving "slower" 34 % (STOP / SLOW / LEAD). D155 had GO 20, HOLD 20, the other four 15 each, and no ROLL / MACC.
SHARE = {"GO": 0.15, "HOLD": 0.15, "ROLL": 0.12, "ACCEL": 0.12, "MACC": 0.12, "STOP": 0.11, "SLOW": 0.11, "LEAD": 0.12}
FASTER, SLOWER = ("GO", "ROLL", "ACCEL", "MACC"), ("HOLD", "STOP", "SLOW", "LEAD")
BAL_CLIP = (2 / 3, 1.5)     # the zero-push balance may change one side's weight in a band by at most this factor
# loss pull per unit draw weight (train_dagger.py): main loss l_mix + anchor 0.25 x 0.5 x (l_c + l_p) = 1.25 toward the
# human; keep toward P4b on keep_accel = 1 rows: --keep-weight 1.0, x5 on boosted rows (run_lon3.sh COMMON:
# --keep-boost 5 --keep-boost-heading 15 --keep-boost-speed 1.944 --keep-boost-tags turn,gt_lane_change)
C_MAIN, KEEP_W, KEEP_BOOST = 1.25, 1.0, 5.0
BOOST_TAGS, BOOST_HEADING, BOOST_SPEED = ("turn", "gt_lane_change"), 15.0, 1.944


def coc_class(coc: pd.Series) -> pd.Series:
    """Action class of the model's own CoC: go / stop / slow / follow / other (the 40 openings in the manifest)."""
    head = coc.fillna("").astype(str).str.split(r" since | due to | because ", regex=True).str[0].str.strip()
    out = pd.Series("other", index=coc.index)
    out[head.str.startswith(("Accelerate", "Resume", "Begin", "Proceed"))] = "go"
    out[head.str.startswith(("Stop", "Yield", "Wait", "Come to"))] = "stop"
    out[head.str.startswith(("Slow", "Decelerate"))] = "slow"
    out[head.str.startswith("Keep distance")] = "follow"
    return out


def keep_boosted(df: pd.DataFrame) -> np.ndarray:
    """train_dagger.py keep_boosted() with run_lon3.sh's flags (tag substring, |heading change| > 15 deg, speed < 7 km/h)."""
    tags = df.tags.where(df.tags.map(lambda x: isinstance(x, str)), "")
    b = np.zeros(len(df), bool)
    for t in BOOST_TAGS:
        b |= tags.str.contains(t, regex=False).to_numpy()
    b |= (df.heading_change_5s_deg.abs() > BOOST_HEADING).fillna(False).to_numpy()
    b |= (df.speed_mps < BOOST_SPEED).fillna(False).to_numpy()
    return b


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--meas", default="<SFT_ROOT>/dagger/eval/p4b_loncand.w*.parquet")   # run_lon3.sh writes to dagger/eval (10-15 fix)
    ap.add_argument("--out", type=Path, default=M)
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    excl = {s.strip() for s in open("<HOME>/jm/SFT/scenes/exclude_from_training.txt") if s.strip()}
    man = pd.read_parquet("<SFT_ROOT>/manifest.parquet")
    feat = pd.read_parquet("<SFT_ROOT>/pipeline/lon_features.parquet")[KEY + ["lon_group", "v_now", "v_3", "vmin_5"]]
    man = man.merge(feat, on=KEY, how="left", validate="1:1")
    assert man.lon_group.notna().all()
    meas = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(a.meas))])
    assert "pathdev_3s" in meas, "measurement has no pathdev_3s (eval_openloop.py before D153 path deviation)"
    meas = meas[KEY + ["lon_1.6s", "lon_3s", "lat_1.6s", "pathdev_3s"]].rename(
        columns={"lon_1.6s": "p4b_lon16", "lon_3s": "p4b_lon3", "lat_1.6s": "p4b_lat16", "pathdev_3s": "p4b_pathdev3"})
    man = man.merge(meas, on=KEY, how="left", validate="1:1")
    train = (man.split == "train") & ~man.scene_id.isin(excl)
    man["keep_accel"] = np.where(man.lon_group == "PLAIN", 1.0, 0.0)
    rep = {"measured_rows": int(man.p4b_lon3.notna().sum()), "train_rows": int(train.sum())}

    # ---------------- lon_h ----------------
    h = man.copy()
    h["weight"] = 0.0
    measured = train & h.lon_group.isin(EV) & h.p4b_lon3.notna()
    # speed is taught only where P4b's planned PATH matches the human's:
    # the human's speed is the speed for the human's path; where P4b plans another path, the target would mix the two
    lat_ok = measured & (h.p4b_pathdev3 <= LAT_OK)
    rep["lateral_ok_share_by_group"] = {g: round(float(lat_ok[measured & (h.lon_group == g)].mean()), 3) for g in EV}
    rep["dropped_lateral_wrong_rows"] = int((measured & ~lat_ok).sum())
    # the human's action must not contradict the model's own CoC (it cannot change the CoC: VLM frozen, see top)
    h["cc"] = coc_class(h.coc)
    contra = (h.lon_group.isin(FASTER) & h.cc.isin(["stop", "slow"])) | (h.lon_group.isin(SLOWER) & (h.cc == "go"))
    rep["dropped_coc_contradicting_rows"] = {g: int((lat_ok & contra & (h.lon_group == g)).sum()) for g in EV}
    rep["dropped_coc_rows_mean_delta_m"] = {g: round(float(-h.loc[lat_ok & contra & (h.lon_group == g), "p4b_lon3"].mean()), 3)
                                            for g in EV if (lat_ok & contra & (h.lon_group == g)).any()}
    ev = lat_ok & ~contra
    h["delta"] = np.nan
    h.loc[ev, "delta"] = -h.loc[ev, "p4b_lon3"]
    # rows where P4b already matches the human (|delta| < 0.3 m at 3 s) are anchors: their speed is held to P4b too
    anchor = ev & (h.delta.abs() < ANCHOR_M)
    h.loc[anchor, "keep_accel"] = 1.0
    rep["event_rows"] = int(ev.sum())
    rep["anchor_rows (P4b already right, speed held)"] = int(anchor.sum())
    rep["mean_delta_by_group_m"] = {g: round(float(h.loc[ev & (h.lon_group == g), "delta"].mean()), 3) for g in EV}
    rep["share_wrong_by_group"] = {g: round(float((h.loc[ev & (h.lon_group == g), "delta"].abs() >= ANCHOR_M).mean()), 3) for g in EV}
    hard = h.delta.abs().clip(0.3, 3.0)
    for g in EV:
        sel = ev & (h.lon_group == g)
        h.loc[sel, "weight"] = SHARE[g] * hard[sel] / hard[sel].sum()
    # signed push balance per human-speed band: the speed knob must not move inside any band (P5b/P5c2, D124).
    # Measured as the shift the band's loss settles at if the model cannot tell the band's rows apart (see top):
    # rows held to P4b (event anchors, plain rows; keep x5 when boosted) pull back, rows taught from the human only push.
    h["band"] = pd.cut(h.v_now, [-1, 0.5, 8.33, 15, 99], labels=["standstill", "<30 km/h", "30-54", ">=54"])
    h["kw"] = KEEP_W * np.where(keep_boosted(h), KEEP_BOOST, 1.0)
    pl = train & (h.lon_group == "PLAIN") & (h.cc != "stop")     # plain driving; not against a stop / yield CoC
    rep["dropped_plain_rows_against_stop_coc"] = int((train & (h.lon_group == "PLAIN") & (h.cc == "stop")).sum())
    bal = {}
    for b in ["standstill", "<30 km/h", "30-54", ">=54"]:
        sel = ev & (h.band == b)
        if sel.sum() == 0:
            continue
        w, d = h.loc[sel, "weight"].to_numpy(), h.loc[sel, "delta"].to_numpy()
        c_e = C_MAIN + h.loc[sel, "keep_accel"].to_numpy() * h.loc[sel, "kw"].to_numpy()
        # plain rows of the band, at their final weight (0.5 / n each; event rows end at ~0.5 x w): d = 0, held by keep
        hold_pl = 0.5 / pl.sum() * (C_MAIN + h.loc[pl & (h.band == b), "kw"].to_numpy()).sum()
        W = w.sum()

        def eff(wv):
            wv = wv * W / wv.sum()
            return float(C_MAIN * 0.5 * (wv * d).sum() / (0.5 * (wv * c_e).sum() + hold_pl))

        P, N = (w * d)[d > 0].sum(), (w * -d)[d < 0].sum()
        before, eff_before = (P - N) / W, eff(w)
        a = b_ = 1.0
        if P > 0 and N > 0:
            Wp, Wn, W0 = w[d > 0].sum(), w[d < 0].sum(), w[d == 0].sum()
            a = (W - W0) / (Wp + (P / N) * Wn)
            b_ = a * P / N
            a, b_ = float(np.clip(a, *BAL_CLIP)), float(np.clip(b_, *BAL_CLIP))
        w2 = np.where(d > 0, w * a, np.where(d < 0, w * b_, w))
        w2 = w2 * W / w2.sum()
        res, cut = eff(w2), 1.0
        if abs(res) > CAP_PUSH:              # still above the cap: shrink the dominant side until the cap holds
            sgn = 1.0 if res > 0 else -1.0
            pos = d > 0 if res > 0 else d < 0
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if sgn * eff(np.where(pos, w2 * mid, w2)) > CAP_PUSH:
                    hi = mid
                else:
                    lo = mid
            cut = lo
            w2 = np.where(pos, w2 * cut, w2)
            w2 = w2 * W / w2.sum()
            res = eff(w2)
        h.loc[sel, "weight"] = w2
        bal[b] = {"rows": int(sel.sum()), "event_push_before_m": round(float(before), 3),
                  "effective_shift_before_m": round(eff_before, 3), "faster_x": round(a, 3), "slower_x": round(b_, 3),
                  "dominant_cut_x": round(cut, 3), "event_push_after_m": round(float((w2 * d).sum() / w2.sum()), 3),
                  "effective_shift_after_m": round(res, 3)}
    rep["push_balance_by_band"] = bal
    # per-scene cap within the event part, then 50 % event / 50 % plain
    for _ in range(20):
        tot = h.loc[ev, "weight"].sum()
        sc = h.loc[ev].groupby("scene_id").weight.sum()
        big = sc[sc > CAP_SCENE * tot]
        if big.empty:
            break
        for s_, t_ in big.items():
            h.loc[ev & (h.scene_id == s_), "weight"] *= CAP_SCENE * tot / t_
    h.loc[ev, "weight"] *= 0.5 / h.loc[ev, "weight"].sum()
    h.loc[pl, "weight"] = 0.5 / pl.sum()
    rep["push_event_total_m"] = round(float(np.average(h.loc[ev, "delta"], weights=h.loc[ev, "weight"])), 3)
    rep["event_draw_share_by_group"] = (h.loc[ev].groupby("lon_group").weight.sum() / h.loc[train, "weight"].sum()).round(4).to_dict()
    rep["event_scenes"] = int(h.loc[ev, "scene_id"].nunique())
    rep["max_scene_share_of_event"] = round(float(h.loc[ev].groupby("scene_id").weight.sum().max() / h.loc[ev, "weight"].sum()), 4)
    rep["keep_accel_share_of_draws"] = round(float(h.loc[train, "weight"].mul(h.loc[train, "keep_accel"]).sum() / h.loc[train, "weight"].sum()), 4)
    h.loc[~train & (h.split == "train"), "weight"] = 0.0
    h.drop(columns=["delta", "band", "kw"]).to_parquet(out / "lon_h.parquet")

    # ---------------- lon_r ----------------
    r = man.copy()
    r.loc[~train & (r.split == "train"), "weight"] = 0.0         # excluded scenes are never drawn
    rep["control_event_share"] = round(float(r.loc[train & r.lon_group.isin(EV), "weight"].sum() / r.loc[train, "weight"].sum()), 4)
    r.to_parquet(out / "lon_r.parquet")

    (out / "lon_manifests.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

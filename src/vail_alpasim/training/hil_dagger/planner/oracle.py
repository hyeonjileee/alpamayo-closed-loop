#!/usr/bin/env python3
"""Oracle driving test of the recovery planner (DAGGER.md 6.0): does the teacher itself get back?

From real off-path moments of logged closed-loop rollouts, the planner drives the car itself in the
official AlpaSim controller (sim.py), re-planning every 16 ticks like the N=16 driver, against the logged
actors; the result is scored by the official scorers and aggregation (rollout_io.py). The same moment of the
logged policy is the baseline.

  alpha = 1.0   the planner drives (the teacher's own ability)
  alpha < 1     the plan is alpha * planner + (1 - alpha) * drift (current lateral velocity held in the GT
                Frenet frame): a driver that follows only part of the correction (DAGGER.md 1-a, appendix B)

Start moments (`select`): per rollout, inside the official scoring window, the first tick of each
excursion that crosses 0.5 / 1 / 2 / 3 m of official lateral distance, if the recorded GT still has >= 3.5 s
ahead in time. Recorded per moment: did the logged excursion end in a failure, and when.

    python oracle.py select --roots R1 R2 ... --out states.parquet [--scenes train.txt] [--max-rollouts N]
    python oracle.py run --states states.parquet --out results.parquet [--alphas 1,0.8,0.5] [--workers 24]
    python oracle.py check-sim --states states.parquet --n 20      # sim fidelity: replay logged plans
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

THRESH = (0.5, 1.0, 2.0, 3.0)
REC_THR = 0.5          # "recovered": official lateral distance back under 0.5 m
MPC_CHECK = True       # the planner also drives each passing candidate through the official controller (D86)
REC_WIN_S = 6.0


def _excursions(lat, ts, t_first, t_cut):
    """Start ticks per threshold crossing inside [t_first, t_cut]; excursion = contiguous lat >= 0.3."""
    out = []
    inwin = (ts >= t_first) & (ts <= t_cut)
    i, n = 0, len(ts)
    while i < n:
        if inwin[i] and lat[i] >= 0.3:
            j = i
            while j + 1 < n and inwin[j + 1] and lat[j + 1] >= 0.3:
                j += 1
            for thr in THRESH:
                hit = np.flatnonzero(lat[i:j + 1] >= thr)
                if len(hit):
                    k = i + int(hit[0])
                    out.append((int(ts[k]), thr, int(ts[i]), int(ts[j])))
            i = j + 1
        else:
            i += 1
    return out


def select(args):
    import rollout_io as rio
    allow = set(Path(args.scenes).read_text().split()) if args.scenes else None
    rows = []
    n_roll = 0
    for root in args.roots:
        for cm in sorted(glob.glob(f"{root}/c*/chunk-manifest.json")):
            run_dir = str(Path(cm).parent)
            cfg = rio.eval_cfg(run_dir)
            for r in json.load(open(cm)).get("results", []):
                if r.get("status") not in ("pass", "fail"):
                    continue
                sc = r["clipgt_id"]
                if allow is not None and sc not in allow:
                    continue
                mp = glob.glob(f"{run_dir}/rollouts/{sc}/*/metrics.parquet")
                asl = glob.glob(f"{run_dir}/rollouts/{sc}/*/rollout.asl")
                if not mp or not asl:
                    continue
                m = pd.read_parquet(mp[0])
                w = m.pivot_table(index="timestamps_us", columns="name", values="values", aggfunc="first").reset_index()
                o = rio.outcome(w, cfg)
                ts = w.timestamps_us.values.astype(np.int64)
                lat = w.lateral_dist_to_gt_trajectory.values
                gt_end = int(ts[-1])
                for t0, thr, t_ex0, t_ex1 in _excursions(lat, ts, o["t_first_us"], o["t_cut_us"]):
                    if gt_end - t0 < 3.5e6:
                        continue
                    failed = o["failure_reason"] is not None and t_ex1 >= o["t_cut_us"] - 100_000
                    after = (ts >= t0) & (ts <= min(o["t_cut_us"], t0 + int(REC_WIN_S * 1e6)))
                    rec = bool((lat[after] < REC_THR).any()) and not (failed and not (lat[after] < REC_THR).any())
                    rows.append({"run_dir": run_dir, "scene_id": sc, "asl": asl[0], "t0_us": t0, "thr": thr,
                                 "lat0": float(lat[ts == t0][0]), "logged_fail": bool(failed),
                                 "logged_reason": o["failure_reason"] if failed else None,
                                 "logged_ttf_s": (o["t_cut_us"] - t0) / 1e6 if failed else np.nan,
                                 "logged_rec": rec, "t_ex0_us": t_ex0})
                n_roll += 1
                if args.max_rollouts and n_roll >= args.max_rollouts:
                    break
    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    print(f"{len(df)} start moments from {df.scene_id.nunique() if len(df) else 0} rollouts; by thr {df.thr.value_counts().to_dict() if len(df) else {}}; logged fail {df.logged_fail.mean() if len(df) else 0:.2f}")


def _dyn(v, yaw_rate, acc):
    """Comfort measures of a driven stretch (0.1 s ticks): max |lateral acc|, min / max longitudinal acc,
    max |jerk|, from the vehicle state (speed, yaw rate, acceleration)."""
    v, w, a = (np.asarray(x, dtype=float) for x in (v, yaw_rate, acc))
    j = np.abs(np.diff(a)) / 0.1 if len(a) > 1 else np.zeros(1)
    return {"lat_max": float(np.abs(v * w).max()), "acc_min": float(a.min()), "acc_max": float(a.max()),
            "jerk_max": float(j.max()), "jerk_p95": float(np.percentile(j, 95))}


def _stop_violations(T, times, poses, speeds, t0, t_cut):
    """Did the car pass a place where it had to stand (DAGGER.md 6.0 stop rules)? Per GT stop ahead at t0:
       line / sign: past the stop point by > 1 m before the human moved off (red light or not yet green)
       sign:        also past it after the human left without standing (< 0.3 m/s for 0.5 s) within 2 m of it
       end:         past a stopped recording end by > 1 m
       passed:      (v3o) a line / sign / end stop the car was already past by 0.5-5 m at t0 while the human stood
                    there: the car moved on > 3 m before the human moved off (it had to brake and stand)
    Returns (n_stops_ahead, n_violated, kinds violated)."""
    s_e, s_prev = [], None
    for p in poses:
        # follow the car along the path (a free projection can land on another part of the path)
        win = None if s_prev is None else (s_prev - 5.0, s_prev + 10.0)
        pr = T.gt.project(np.asarray(p.vec3[:2], dtype=float), float(p.yaw()), None, T.p.proj_max_heading, win)
        s_e.append(np.nan if pr is None else pr[0])
        s_prev = s_prev if pr is None else pr[0]
    s_e, times, speeds = np.asarray(s_e), np.asarray(times, dtype=np.int64), np.asarray(speeds, dtype=float)
    keep = times <= t_cut
    s_e, times, speeds = s_e[keep], times[keep], speeds[keep]
    if not len(s_e) or not np.isfinite(s_e[0]):
        return 0, 0, ""
    n, bad, kinds = 0, 0, []
    for (ta, tb, ss), kind in zip(T.gt.stops, T.stop_kind):
        if kind == "queue":
            continue
        if ss < s_e[0] - 0.5:
            if ss >= s_e[0] - T.p.stop_past_max and ta <= t0 < tb:
                n += 1
                if (np.isfinite(s_e) & (s_e > s_e[0] + 3.0) & (times < tb)).any():
                    bad += 1
                    kinds.append(f"passed_{kind}")
            continue
        n += 1
        past = np.isfinite(s_e) & (s_e > ss + 1.0)
        v_ = past & (times < tb) if kind != "end" else past
        if kind == "sign" and not v_.any() and past.any():
            near = np.isfinite(s_e) & (s_e > ss - 2.0) & (s_e < ss + 1.0) & (speeds < 0.3)
            run = 0
            for x in near:
                run = run + 1 if x else 0
                if run >= 5:
                    break
            v_ = past if run < 5 else v_
        if v_.any():
            bad += 1
            kinds.append(kind)
    return n, bad, ",".join(kinds)


def _cut_kind(w, o) -> str:
    """Why official scoring stops (D87: a non-fault contact also ends it, and the progress counts only up to there)."""
    if o.get("failure_reason"):
        return o["failure_reason"]
    r = w[w.timestamps_us == int(o["t_cut_us"])]
    if len(r) and float(r.iloc[0].get("collision_any", 0)) > 0:
        return "hit_not_at_fault"
    if len(r) and float(r.iloc[0].get("dist_to_gt_trajectory", 0)) >= 4.0:
        return "corridor_past_end"
    return "end"


def _one_rollout(asl, run_dir, starts, alphas, replan_every):
    import rollout_io as rio
    import planner as PL
    import sim as S
    R = rio.load_rollout(asl, run_dir)
    T = PL.Teacher(R)
    csv = R.csv.reset_index(drop=True)
    tcol = csv.timestamp_us.values.astype(np.int64)
    logged_rig = R.ego_rig()
    w_log = rio.metrics_wide(R.inp, R.cfg)
    o_log = rio.outcome(w_log, R.cfg)
    log_cols = {"logged_score": o_log["score"], "logged_progress": o_log.get("progress_clipped_rel", np.nan),
                "logged_cut": _cut_kind(w_log, o_log)}
    # the human's own drive replayed through the scorer: a failure there is a map trap (labels.py drops those states)
    o_gt = rio.outcome(rio.metrics_wide(R.with_ego(R.gt_rig()), R.cfg), R.cfg)
    out = []
    for st in starts:
        k0 = int(np.searchsorted(tcol, st["t0_us"]))
        if k0 >= len(tcol) - 2 or int(tcol[k0]) != st["t0_us"]:
            out.append({**st, "alpha": np.nan, "error": "no_csv_row"})
            continue
        for alpha in alphas:
            t_start = time.time()
            sim = S.ControllerSim(csv.iloc[k0], run_dir, ground=T.ground_z)
            names, fails = [], 0
            lab = []                                 # planned dynamics of the plans that passed (= what labels look like)

            def policy(s, k, alpha=alpha):
                nonlocal fails
                res = T.plan(s.t_us, s.pose, s.speed, s.accel, alpha=alpha, yaw_rate=float(s.states[-1][5]),
                             veh_row=S.row_from_sim(s) if MPC_CHECK else None)
                if res.traj is None:
                    raise RuntimeError("planner: no projection")
                names.append(res.name)
                fails += (not res.ok)
                if res.ok and alpha == 1.0:
                    kin = res.checks["kin"]
                    lab.append((kin["lat_acc"], kin["a_min"], kin["a_max"], kin["jerk_max"]))
                return res.traj

            try:
                tr = S.run(sim, policy, len(tcol) - 1 - k0, replan_every=replan_every)
                ego = S.splice(logged_rig, tr)
                w = rio.metrics_wide(R.with_ego(ego), R.cfg)
                o = rio.outcome(w, R.cfg)
                ts = w.timestamps_us.values.astype(np.int64)
                lat = w.lateral_dist_to_gt_trajectory.values
                after = (ts >= st["t0_us"]) & (ts <= min(o["t_cut_us"], st["t0_us"] + int(REC_WIN_S * 1e6)))
                under = np.flatnonzero(lat[after] < REC_THR)
                # comfort of the oracle drive vs the logged policy over the same stretch (up to the official cut)
                X = np.asarray(sim.states)
                n_d = max(2, min(len(X), int((o["t_cut_us"] - st["t0_us"]) // 100_000) + 1))
                dyn = _dyn(X[:n_d, 3], X[:n_d, 5], X[:n_d, 7])
                lg = csv.iloc[k0:k0 + n_d]
                dyn_l = _dyn(lg.vx.values, lg.wz.values, lg.acceleration.values)
                stops_n, stops_bad, stops_kind = _stop_violations(T, sim.times, sim.poses, X[:, 3], st["t0_us"], o["t_cut_us"])
                # standing still where the human kept moving (the planner stopped for something that is not there)
                kk = [i for i, t in enumerate(sim.times) if t <= o["t_cut_us"]]
                v_h = np.array([float(T.gt.v_human(T._s_of(sim.poses[i]))) for i in kk])
                stuck_s = 0.1 * float(np.sum((X[kk, 3] < 0.3) & (v_h > 2.0)))
                lgr = [logged_rig.interpolate_pose(int(t)) for t in tcol[k0:]]
                t_cut_l = st["t0_us"] + int(st["logged_ttf_s"] * 1e6) if st["logged_fail"] else 2**62
                _, stops_bad_l, _ = _stop_violations(T, tcol[k0:], lgr, csv.vx.values[k0:], st["t0_us"], t_cut_l)
                gt_trap = o_gt["failure_reason"] is not None and o_gt["t_cut_us"] >= st["t0_us"] - 1_000_000
                out.append({**st, **log_cols, "alpha": alpha, "score": o["score"], "reason": o["failure_reason"],
                            "gt_reason": o_gt["failure_reason"] if gt_trap else None,
                            "gt_ttf_s": (o_gt["t_cut_us"] - st["t0_us"]) / 1e6 if gt_trap else np.nan,
                            "progress": o.get("progress_clipped_rel", np.nan), "cut": _cut_kind(w, o),
                            "fail": o["failure_reason"] is not None,
                            "ttf_s": (o["t_cut_us"] - st["t0_us"]) / 1e6 if o["failure_reason"] else np.nan,
                            "rec": len(under) > 0, "t_rec_s": float(under[0]) / 10 if len(under) else np.nan,
                            "max_lat_after": float(lat[ts >= st["t0_us"]].max()) if (ts >= st["t0_us"]).any() else np.nan,
                            "lat_end": float(lat[after][-1]) if after.any() else np.nan,
                            "plans": len(names), "plans_default": sum(n == "default" for n in names),
                            "plans_infeasible": fails, "plan_names": ",".join(names), "sec": time.time() - t_start,
                            **{f"dyn_{k}": v for k, v in dyn.items()}, **{f"dynlog_{k}": v for k, v in dyn_l.items()},
                            "stops_ahead": stops_n, "stops_violated": stops_bad, "stops_violated_kind": stops_kind,
                            "stops_violated_logged": stops_bad_l, "stuck_s": stuck_s,
                            "label_lat_max": max((x[0] for x in lab), default=np.nan),
                            "label_acc_min": min((x[1] for x in lab), default=np.nan),
                            "label_acc_max": max((x[2] for x in lab), default=np.nan),
                            "label_jerk_max": max((x[3] for x in lab), default=np.nan),
                            "error": None})
            except Exception as e:
                out.append({**st, "alpha": alpha, "error": repr(e)[:300] + " | " + traceback.format_exc()[-300:]})
    return out


def run(args):
    st = pd.read_parquet(args.states)
    alphas = [float(a) for a in args.alphas.split(",")]
    groups = list(st.groupby(["asl", "run_dir"]))
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_one_rollout, asl, rd, g.to_dict("records"), alphas, args.replan_every): asl for (asl, rd), g in groups}
        for i, f in enumerate(as_completed(futs)):
            try:
                res.extend(f.result())
            except Exception as e:
                res.append({"asl": futs[f], "error": repr(e)[:300]})
            if (i + 1) % 10 == 0 or i + 1 == len(futs):
                print(f"{i + 1}/{len(futs)} rollouts, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(res).to_parquet(args.out)
    df = pd.DataFrame(res)
    df.to_parquet(args.out)
    summarize(df)


def summarize(df):
    ok = df[df.error.isna()].copy() if "error" in df else df.copy()
    for c in ("rec", "fail", "logged_fail", "logged_rec"):
        if c in ok:
            ok[c] = ok[c].astype(bool)          # object columns (NaN rows of errors): `~` would misbehave
    print(f"\nrows {len(df)}, errors {int(df.error.notna().sum()) if 'error' in df else 0}")
    base = ok.drop_duplicates(["asl", "t0_us", "thr"])
    print(f"logged policy at the same moments: fail {base.logged_fail.mean():.3f}, recovered(<0.5 m in 6 s) {base.logged_rec.mean():.3f}  (n={len(base)})")
    for a, g in ok.groupby("alpha"):
        print(f"alpha {a:.1f}: fail {g.fail.mean():.3f} [{g.reason.value_counts().to_dict()}] recovered {g.rec.mean():.3f} "
              f"| t_rec median {g.t_rec_s.median():.1f}s | plans infeasible {g.plans_infeasible.sum()}/{g.plans.sum()} | n={len(g)}")
        for thr, h in g.groupby("thr"):
            lb = h.logged_fail.mean()
            print(f"   lat>={thr:.1f}: fail {h.fail.mean():.3f} (logged {lb:.3f})  recovered {h.rec.mean():.3f} (logged {h.logged_rec.mean():.3f})  n={len(h)}")
        lf = g[g.logged_fail]
        if len(lf):
            print(f"   of the logged FAILURES (n={len(lf)}): oracle fails {lf.fail.mean():.3f}, recovers {lf.rec.mean():.3f}")
        sv = g[~(g.logged_fail & (g.logged_ttf_s < 1.0))]
        print(f"   without doomed moments (logged failure < 1 s away; n={len(sv)}): fail {sv.fail.mean():.3f} "
              f"[{sv.reason.value_counts().to_dict()}] recovered {sv.rec.mean():.3f}")
        if "stuck_s" in sv:
            print(f"   stood still >= 3 s where the human kept moving (> 2 m/s): {int((sv.stuck_s.astype(float) >= 3.0).sum())}/{len(sv)}"
                  f" (>= 1 s: {int((sv.stuck_s.astype(float) >= 1.0).sum())}); mean official score {sv.score.astype(float).mean():.3f}")
        if "gt_reason" in sv:
            trap = sv.gt_reason.notna()
            print(f"   map traps (the human's own drive fails the scorer after t0): {int(trap.sum())}; outside them: "
                  f"fail {sv[~trap].fail.mean():.3f} [{sv[~trap].reason.value_counts().to_dict()}] n={int((~trap).sum())}")
        if "cut" in sv and "logged_score" in sv:
            part = lambda sc, fl: int(((sc.astype(float) < 1.0) & ~fl).sum())
            print(f"   D87: passed below 80% progress (partial score) {part(sv.score, sv.fail)} vs logged "
                  f"{part(sv.logged_score, sv.logged_fail.astype(bool))} | scoring ended by a non-fault hit "
                  f"{int((sv.cut == 'hit_not_at_fault').sum())} vs logged {int((sv.logged_cut == 'hit_not_at_fault').sum())}"
                  f" | mean score {sv.score.astype(float).mean():.3f} vs logged {sv.logged_score.astype(float).mean():.3f}")
        if "stops_ahead" in g:
            print(f"   stop rules: stops ahead {int(g.stops_ahead.sum())}, violated {int(g.stops_violated.sum())} "
                  f"({pd.Series([k for x in g.stops_violated_kind.fillna('') for k in str(x).split(',') if k]).value_counts().to_dict()}) "
                  f"| logged policy violated {int(g.stops_violated_logged.sum())}")
            q = lambda c: np.nanpercentile(g[c].astype(float), [50, 95, 100]).round(2)
            if "label_lat_max" in g and g.label_lat_max.notna().any():
                print(f"   labels (plans that passed; p50/p95/max over moments): |lat acc| {q('label_lat_max')} | "
                      f"min acc {np.nanpercentile(g.label_acc_min.astype(float), [50, 5, 0]).round(2)} | "
                      f"max acc {q('label_acc_max')} | |jerk| {q('label_jerk_max')}")
            print(f"   comfort (p50/p95/max over moments) oracle vs logged: |lat acc| {q('dyn_lat_max')} vs {q('dynlog_lat_max')}"
                  f" | min acc {np.nanpercentile(g.dyn_acc_min, [50, 5, 0]).round(2)} vs {np.nanpercentile(g.dynlog_acc_min, [50, 5, 0]).round(2)}"
                  f" | |jerk| max {q('dyn_jerk_max')} vs {q('dynlog_jerk_max')}")


def check_sim(args):
    """Replay the logged driver plans from each start moment and compare the official outcome."""
    import planner as PL
    import rollout_io as rio
    import sim as S
    from alpasim_utils.geometry import trajectory_from_grpc
    st = pd.read_parquet(args.states).drop_duplicates("asl").sample(args.n, random_state=0)
    same = 0
    for r in st.itertuples():
        R = rio.load_rollout(r.asl, r.run_dir)
        csv = R.csv.reset_index(drop=True)
        k0 = int(np.searchsorted(csv.timestamp_us.values, r.t0_us))
        g = PL.GTPath(R.gt_rig(), PL.Params())

        def ground(p, t, g=g):
            pr = g.project(np.asarray(p.vec3[:2], dtype=float), float(p.yaw()), t)
            return None if pr is None else float(g.at(pr[0])[2])
        sim = S.ControllerSim(csv.iloc[k0], r.run_dir, ground=ground)
        # new plan only at the logged inference ticks (fresh 65-pose responses); in between the frozen
        # plan is served by suffix, exactly as the oracle drives its own plans
        state = {"plan": trajectory_from_grpc(R.driver[int(csv.timestamp_us[k0])].trajectory)}

        def pol(s, k):
            resp = R.driver[s.t_us]
            if len(resp.trajectory.poses) >= 65:
                state["plan"] = trajectory_from_grpc(resp.trajectory)
            return state["plan"]
        tr = S.run(sim, pol, len(csv) - 1 - k0, replan_every=1)
        o1 = rio.outcome(rio.metrics_wide(R.with_ego(S.splice(R.ego_rig(), tr)), R.cfg), R.cfg)
        o0 = rio.outcome(rio.metrics_wide(R.inp, R.cfg), R.cfg)
        s = (o0["failure_reason"] == o1["failure_reason"]) and abs(o0["score"] - o1["score"]) < 0.02
        same += s
        print(f"{r.scene_id[7:15]} logged {o0['score']:.3f} {o0['failure_reason']} | sim {o1['score']:.3f} {o1['failure_reason']} | {'OK' if s else 'DIFF'}", flush=True)
    print(f"same outcome {same}/{len(st)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("select")
    a.add_argument("--roots", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--scenes", default=None)
    a.add_argument("--max-rollouts", type=int, default=0)
    b = sub.add_parser("run")
    b.add_argument("--states", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--alphas", default="1.0,0.8,0.5")
    b.add_argument("--workers", type=int, default=24)
    b.add_argument("--replan-every", type=int, default=16)
    c = sub.add_parser("check-sim")
    c.add_argument("--states", required=True)
    c.add_argument("--n", type=int, default=20)
    s = sub.add_parser("summary")
    s.add_argument("--results", required=True)
    args = ap.parse_args()
    if args.cmd == "select":
        select(args)
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "check-sim":
        check_sim(args)
    else:
        summarize(pd.read_parquet(args.results))

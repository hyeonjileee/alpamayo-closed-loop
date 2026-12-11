#!/usr/bin/env python3
"""B targets for the guard-in-the-loop lateral DAgger (D257).
The labels (after cap_push.py: pushes measured from the EXECUTED plan = after the guard) become
    target = label' - delta,   delta = executed plan - the model's own plan = the guard's shift at that tick
on the rows whose fresh plan (t0) the guard v1 changed (fire in the collection's route-guard.jsonl); other rows keep label'.
So the model learns only what is still missing after the guard, not the guard's own pull.
delta: the route the driver held at t0 (route messages + poses replayed up to t0, the guard's own merge code) and the inverse of
the v1 shift on every pose of the executed plan: |d_exec| = |d_raw| (1 - r BETA) if BETA |d_raw| <= CAP else |d_raw| - r CAP,
r = min(tau / RAMP, 1); poses past the route's reach keep the last shift (as the guard does). delta is moved into the t0 ego
frame, interpolated at the label times 0.1 .. 6.4 s and subtracted from x, y; rotations re-made from the tangent (cap_push).
    python -I b_residual.py <dag.parquet> <dag.labels.npz> <out stem> [--workers 12]
    python -I b_residual.py --selftest <shadow run root> [n]   # forward-shift shadow plans, invert, compare with the truth"""
import json, math, os, sys, tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "<SFT_ROOT>/analysis/qsel/route_guard/deploy_guard"); sys.path.insert(1, "<HOME>/jm/SFT/sft/dagger")
os.environ.setdefault("JM_COC_Q_AUDIT_PATH", tempfile.mkdtemp() + "/a.jsonl"); os.environ["JM_ROUTE_GUARD"] = "shadow"
for k in ("JM_GUARD_REACH", "JM_GUARD_ESC"): os.environ[k] = "0"          # v1 (the collection image)
from route_nav.route_guard import RouteGuard
from route_nav.types import Pose2D, RouteObservation
TAU = (np.arange(64) + 1) * 0.1
G = RouteGuard(); BETA, CAP, RAMP = G.beta, G.cap, G.ramp_s


def fired_ticks(run_dir, session):
    f = Path(run_dir) / "driver" / "route-guard.jsonl"
    if not f.exists(): return None
    out = set()
    for line in open(f):
        d = json.loads(line)
        if d.get("event") == "guard" and d.get("session_uuid") == session and d.get("fire"): out.add(int(d["t"]))
    return out


def invert(route, t0, times, xy):
    """delta (N x 2, local frame) = executed - raw for a plan the v1 guard shifted at t0"""
    out = np.zeros_like(xy); last = np.zeros(2)
    for i, (t, q) in enumerate(zip(times, xy)):
        tau = (int(t) - t0) / 1e6
        if tau <= 0.0: continue
        st, d, n = route.project(q)
        if route.covers(st) and abs(d) > 1e-9:
            r = min(tau / RAMP, 1.0); a = abs(d)
            raw = a / (1.0 - r * BETA) if a <= CAP * (1.0 - r * BETA) / BETA else a + r * CAP
            last = (a - raw) * math.copysign(1.0, d) * n
        out[i] = last
    return out


def feeder(R):
    e = R.ego_rig(); et = np.asarray(e.timestamps_us, np.int64); ep = np.asarray(e.positions); eq = np.asarray(e.quaternions)
    yaw = np.arctan2(2 * (eq[:, 3] * eq[:, 2] + eq[:, 0] * eq[:, 1]), 1 - 2 * (eq[:, 1] ** 2 + eq[:, 2] ** 2))
    rt = list(R.inp.routes.timestamps_us); rr = list(R.inp.routes.routes_in_rig_frame)
    g = RouteGuard(); g.start("s"); st = {"ip": 0, "ir": 0}
    def upto(t0):
        while st["ip"] < len(et) and et[st["ip"]] <= t0:
            i = st["ip"]; g.submit_pose("s", Pose2D(int(et[i]), float(ep[i, 0]), float(ep[i, 1]), float(yaw[i]))); st["ip"] += 1
        while st["ir"] < len(rt) and rt[st["ir"]] <= t0:
            i = st["ir"]; g.submit_route("s", RouteObservation(int(rt[i]), np.asarray(rr[i])[:, :2])); st["ir"] += 1
        return g._session("s").route
    return e, upto


def deltas_of(asl, run_dir, rows):
    """{moment_id: (64, 2) delta in the t0 ego frame at the label times, or 0 for not-fired rows, or an error string}"""
    import rollout_io as rio
    out = {}
    try:
        R = rio.load_rollout(asl, run_dir, with_map=False)
        session = Path(asl).parent.name; fired = fired_ticks(run_dir, session)
        if fired is None: return {r["moment_id"]: "no guard log" for r in rows}
        e, upto = feeder(R)
    except Exception as ex:  # noqa: BLE001
        return {r["moment_id"]: f"load error {ex!r}"[:80] for r in rows}
    for r in sorted(rows, key=lambda x: int(x["t0_us"])):
        t0 = int(r["t0_us"]); route = upto(t0)
        if t0 not in fired: out[r["moment_id"]] = 0; continue
        try:
            ps = R.driver[t0].trajectory.poses
            times = np.array([p.timestamp_us for p in ps], np.int64); xy = np.array([(p.pose.vec.x, p.pose.vec.y) for p in ps])
            dl = invert(route, t0, times, xy)
            T0 = np.asarray(e.interpolate_pose(t0).as_se3(), dtype=np.float64)
            d3 = np.column_stack([dl, np.zeros(len(dl))]) @ T0[:3, :3]                  # rotate into the t0 ego frame
            pt = (times - t0) / 1e6
            out[r["moment_id"]] = np.stack([np.interp(TAU, pt, d3[:, j]) for j in range(2)], axis=1)
        except Exception as ex:  # noqa: BLE001
            out[r["moment_id"]] = f"error {ex!r}"[:80]
    return out


def rots_of(xy):
    from labels import tangent_yaws
    yaws = tangent_yaws(np.vstack([[0.0, 0.0], xy]), 0.0)[1:]
    c, s = np.cos(yaws), np.sin(yaws); rot = np.zeros((len(xy), 3, 3))
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = c, -s, s, c, 1.0
    return rot.astype(np.float32)


def selftest(root, n):
    """shadow drives: raw = logged plan. Shift it with the guard's own code where the shadow fired, invert, compare."""
    import rollout_io as rio
    errs, mags, cnt = [], [], 0
    for asl in sorted(Path(root).glob("c*/rollouts/*/*/rollout.asl"))[:n]:
        R = rio.load_rollout(str(asl), with_map=False); fired = fired_ticks(asl.parents[3], asl.parent.name)
        if not fired: continue
        e, upto = feeder(R)
        for t0 in sorted(fired):
            if t0 not in R.driver: continue
            route = upto(t0); ps = R.driver[t0].trajectory.poses
            times = np.array([p.timestamp_us for p in ps], np.int64); raw = np.array([(p.pose.vec.x, p.pose.vec.y) for p in ps])
            shift = G.shift(route, t0, times, raw); dl = invert(route, t0, times, raw + shift)
            errs.append(float(np.abs(dl - shift).max())); mags.append(float(np.hypot(*shift[min(int(np.searchsorted(times, t0 + 3_000_000)), len(times) - 1)]))); cnt += 1
    e = np.array(errs)
    print(f"selftest: {cnt} fired shadow plans; |recovered delta - true shift| max over the plan: median {np.median(e) * 100:.2f} cm, "
          f"p99 {np.percentile(e, 99) * 100:.2f} cm, max {e.max() * 100:.2f} cm; true shift at 3 s: median {np.median(mags):.2f} m, max {max(mags):.2f} m")


def main():
    if sys.argv[1] == "--selftest":
        return selftest(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20)
    dag, lab, out = sys.argv[1], sys.argv[2], sys.argv[3]
    nw = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
    D = pd.read_parquet(dag); z = np.load(lab); keys = [str(k) for k in z["keys"]]; idx = {k: i for i, k in enumerate(keys)}
    FX, FR, V = z["future_xyz"].copy(), z["future_rot"].copy(), z["valid"]
    groups = [(a, g.run_dir.iloc[0], g[["moment_id", "t0_us"]].to_dict("records")) for a, g in D.groupby("asl")]
    res = {}
    with ProcessPoolExecutor(nw) as ex:
        for f in as_completed([ex.submit(deltas_of, *g) for g in groups]): res.update(f.result())
    bad = {k: v for k, v in res.items() if isinstance(v, str)}
    fired = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    for k, dl in fired.items():
        i = idx[k]; new = FX[i].astype(np.float64); new[:, :2] -= dl
        FX[i] = new.astype(np.float32); FR[i] = rots_of(new[:, :2])
    D["guard_fired_t0"] = D.moment_id.map(lambda k: k in fired)
    D["guard_delta3_m"] = D.moment_id.map(lambda k: float(np.hypot(*fired[k][29])) if k in fired else 0.0)
    D["guard_delta_err"] = D.moment_id.map(lambda k: bad.get(k, ""))
    if "c3" in D: D["c3_before_b"] = D.c3
    d3 = D.guard_delta3_m[D.guard_fired_t0]
    print(f"rows {len(D)}; guard fired at t0 on {len(fired)} ({len(fired) / max(len(D), 1):.0%}); no delta {len(bad)} "
          f"({pd.Series(list(bad.values())).value_counts().head(3).to_dict() if bad else '-'}); |delta| at 3 s on fired rows: "
          f"{d3.quantile([.1, .5, .9]).round(3).to_dict() if len(d3) else '-'}")
    D.to_parquet(f"{out}.parquet", index=False); np.savez(f"{out}.labels.npz", keys=np.array(keys, dtype=str), future_xyz=FX, future_rot=FR, valid=V)
    print("wrote", f"{out}.parquet", f"{out}.labels.npz")


if __name__ == "__main__":
    main()

"""Geometric candidates of the value function (D326 / D328), shared by the offline labels (geo_outcomes.py) and the driver
(ctx_geo/entrypoint_vf.py). All work in the local frame on the plan as it would be sent: 65 poses, index 0 = the car now, 0.1 s apart,
with the route guard's session (g: RouteGuard, its route Polyline and the car's Pose2D):
  lk  lane keep: every pose pulled sideways toward the stored route as the guard's shift, strong (beta 1.0, cap 2.0 m, ramp 2.0 s);
      speed profile unchanged. Only when the route covers the car.
  go  start: only when the car is below 1 m/s and the plan advances < 2 m in 3.2 s; along the stored route (the car's offset fading
      out over 2 s; straight along the car's yaw when the route does not cover the car), 1.2 m/s^2 up to 8 m/s.
  ts  turn slow: the guard v4 TCAP re-timing along the plan's own path under the route-curvature speed cap (ALAT 2.0, KMIN 0.02,
      ADEC 2.0, ABRAKE 3.0, VMIN 3.0), any cut kept, never ahead of the plan. Only when the route covers the car.
Parameters fixed before any outcome was seen (D328)."""
import math
import numpy as np
from route_nav import route_guard as RG

TYPES = ("lk", "go", "ts")
LK = dict(beta=1.0, cap=2.0, ramp=2.0)
GO = dict(v_car=1.0, adv=2.0, acc=1.2, v_top=8.0, fade=2.0)
TS = dict(alat=2.0, kmin=0.02, adec=2.0, abrake=3.0, vmin=3.0)


def retime(xy, k):
    """65 poses re-timed by k as the q3 candidate (cand_outcomes.py)"""
    if k == 1.0: return xy
    ti = np.minimum(k * np.arange(1, 65), 64.0)
    return np.vstack([xy[0], np.column_stack([np.interp(ti, np.arange(65), xy[:, 0]), np.interp(ti, np.arange(65), xy[:, 1])])])


def covered(g, route, car):
    if route is None or car is None: return False
    sc, _, _ = g._project(route, car.xy, car.yaw_rad)
    return route.covers(sc)


def lane_keep(g, route, now, times, xy, car_yaw):
    hd = RG._tangent_yaws(xy, car_yaw); out = np.zeros_like(xy); last = np.zeros(2)
    for i, (t, q) in enumerate(zip(times, xy)):
        tau = (int(t) - now) / 1e6
        if tau <= 0.0: continue
        st, d, nrm = g._project(route, q, hd[i])
        if route.covers(st):
            last = -math.copysign(1.0, d) * min(tau / LK["ramp"], 1.0) * min(LK["beta"] * abs(d), LK["cap"]) * nrm
        out[i] = last
    return xy + out


def start(g, route, car, now, times):
    """-> (poses, whether they follow the route)"""
    tau = (np.asarray(times, np.int64) - now) / 1e6; t_top = GO["v_top"] / GO["acc"]
    s_t = np.where(tau <= t_top, 0.5 * GO["acc"] * tau ** 2, 0.5 * GO["acc"] * t_top ** 2 + GO["v_top"] * (tau - t_top))
    if covered(g, route, car):
        sc, e, _ = g._project(route, car.xy, car.yaw_rad)
        ss = np.minimum(sc + s_t, route.length); i = np.clip(np.searchsorted(route.cum, ss) - 1, 0, len(route.d) - 1)
        nrm = np.column_stack([-route.d[i, 1], route.d[i, 0]]) / np.maximum(route.seg_len[i], 1e-9)[:, None]
        pts = np.column_stack([np.interp(ss, route.cum, route.p[:, 0]), np.interp(ss, route.cum, route.p[:, 1])])
        return pts + (e * np.maximum(0.0, 1.0 - tau / GO["fade"]))[:, None] * nrm, True
    return np.asarray(car.xy, np.float64) + s_t[:, None] * np.array([math.cos(car.yaw_rad), math.sin(car.yaw_rad)]), False


def turn_slow(g, route, car, now, times, xy):
    sc, _, _ = g._project(route, car.xy, car.yaw_rad)
    prof = RG._cap_profile(route, sc, TS["alat"], TS["kmin"], TS["adec"], TS["vmin"])
    if prof is None: return xy.copy()          # < 12 m of route ahead: nothing to cap
    ss, vcap = prof; tau = (np.asarray(times, np.int64) - now) / 1e6; dt = np.diff(tau)
    seg = np.hypot(*np.diff(xy, axis=0).T); S = np.concatenate([[0.0], np.cumsum(seg)]); vo = seg / dt; Sn = S.copy(); vprev = vo[0]
    for i in range(len(dt)):
        st = sc + Sn[i]; vc = float(np.interp(st, ss, vcap)) if st <= ss[-1] else math.inf
        vi = min(max(min(vo[i], vc), vprev - TS["abrake"] * dt[i], 0.0), vo[i]); Sn[i + 1] = Sn[i] + vi * dt[i]; vprev = vi
    return np.column_stack([np.interp(Sn, S, xy[:, 0]), np.interp(Sn, S, xy[:, 1])])


def make(typ, g, route, car, now, times, xy, v_car):
    """the candidate's 65 poses, or None where it does not exist (lk / ts: route not covering the car; go: not stopped)"""
    if typ == "lk":
        return lane_keep(g, route, now, times, xy, car.yaw_rad) if covered(g, route, car) else None
    if typ == "ts":
        return turn_slow(g, route, car, now, times, xy) if covered(g, route, car) else None
    if typ == "go":
        if not (v_car < GO["v_car"] and float(np.hypot(*(xy[32] - xy[0]))) < GO["adv"]): return None
        p, _ = start(g, route, car, now, times); p[0] = xy[0]
        return p
    raise ValueError(typ)


def car_speed(hist):
    """speed over the last 0.2 s from the ego history (16 rig-frame positions 0.1 s apart), as geo_outcomes.py from the poses"""
    h = np.asarray(hist, np.float64)[:, :2]
    return float(np.hypot(*(h[-1] - h[-3]))) / 0.2

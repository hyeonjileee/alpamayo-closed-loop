#!/usr/bin/env python3
"""VG1 plan re-timing (SFT D413): the G1 plan keeps its path; only how fast it is driven along that path changes. Based on fv2c's
speed_layer.retime_plan (the VAIL-plus submission code), with the four defects of D412 fixed:
  1. never past the plan's stop point while the plan stands there - the speed is limited so the car can stop 0.5 m before it, and the
     position is clamped there (except a START on a standing plan, which leaves along the given start path on purpose)
  2. past the plan's end the path continues along the given route's shape (a world polyline ahead), shifted sideways to the plan end's own
     offset (no sideways jump at the joint; only if the route there points within 20 deg of the plan's end heading), else along a robust
     end heading (from the last >= 0.5 m of the path), never along the jitter of standing points; points closer than 5 cm are merged (no
     jitter zig-zags); headings come from the path tangent, not from point differences
  3. a pure function of (the original G1 plan, the decision): the caller keeps the raw plan and calls this again at every decision, so
     re-timings never stack
  4. slowing down too: a target below the plan's speed (down to 0) reached with its own deceleration (e.g. 6 m/s^2 for an emergency)
  + speed-ups stop at the curve speed of the path ahead (lateral accel limit) and at an absolute cap; while ahead of the plan the speed is
    never above the plan's speed at that position (so the car stops where the plan stops), and a seen lead keeps 2 m + 0.5 s x v (fv2c)
All units SI; poses 0.1 s apart; any frame, as long as plan / route / start_path share it.
    retime(plan, v0, target, ...) -> (new_plan, headings, info)  or (None, None, info) when nothing changes"""
import numpy as np

DT = 0.1


def _clean(path, min_seg=0.05):
    """drop points closer than min_seg to the previous kept point"""
    path = np.asarray(path, np.float64)
    if len(path) == 0:
        return path
    keep = [0]
    for i in range(1, len(path)):
        if np.hypot(*(path[i] - path[keep[-1]])) > min_seg:
            keep.append(i)
    return path[keep]


def _arclen(path):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] if len(path) > 1 else np.zeros(len(path))


def _robust_dir(path, min_len=0.5):
    """unit direction of the last >= min_len of the path (None if the whole path is shorter)"""
    if len(path) < 2:
        return None
    end = path[-1]
    for j in range(len(path) - 2, -1, -1):
        d = end - path[j]; n = np.hypot(*d)
        if n >= min_len:
            return d / n
    return None


def extend_path(path, route=None, extra=80.0, cover=4.0, max_dh=20.0):
    """path (cleaned) + its continuation for `extra` m. Along the route's shape, shifted sideways to where the path ends (parallel to the
    route at the path end's own offset, so there is no sideways jump at the joint), when the route passes within `cover` m of the path end
    and its direction there is within `max_dh` deg of the path's end heading; else straight along the robust end heading.
    Returns (extended path, 'route' / 'straight' / 'none')"""
    path = _clean(path)
    u = _robust_dir(path)
    if route is not None and len(route) >= 2 and len(path) >= 1 and u is not None:
        route = _clean(route)
        if len(route) >= 2:
            A, B = route[:-1], route[1:]; AB = B - A; L2 = np.maximum((AB ** 2).sum(1), 1e-12)
            t = np.clip(((path[-1] - A) * AB).sum(1) / L2, 0, 1); Q = A + t[:, None] * AB; dq = np.hypot(*(Q - path[-1]).T); j = int(dq.argmin())
            tr = AB[j] / np.sqrt(L2[j]); nr = np.array([-tr[1], tr[0]]); e = float((path[-1] - Q[j]) @ nr)
            dh = np.degrees(abs((np.arctan2(tr[1], tr[0]) - np.arctan2(u[1], u[0]) + np.pi) % (2 * np.pi) - np.pi))
            if dq[j] <= cover and dh <= max_dh:
                ahead = np.vstack([Q[j], route[j + 1:]]); s = _arclen(ahead); keep = (s > 0.5) & (s <= extra)
                if keep.any():
                    d = np.gradient(ahead, axis=0); d = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]; nrm = np.column_stack([-d[:, 1], d[:, 0]])
                    tail = (ahead + e * nrm)[keep]
                    return _clean(np.vstack([path, tail])), "route"
    if u is None:
        return path, "none"
    steps = np.arange(1.0, extra + 1e-9, 1.0)
    return np.vstack([path, path[-1] + steps[:, None] * u[None]]), "straight"


def _curvature(path):
    """|curvature| at each point of a cleaned path, from the heading change over about +-1.5 m"""
    s = _arclen(path); n = len(path)
    if n < 3:
        return np.zeros(n), s
    k = np.zeros(n)
    for i in range(n):
        a = np.searchsorted(s, s[i] - 1.5); b = min(np.searchsorted(s, s[i] + 1.5), n - 1); a = min(a, max(b - 1, 0))
        if b - a < 2 or s[b] - s[a] < 0.5:
            continue
        h1 = np.arctan2(*(path[a + 1] - path[a])[::-1]); h2 = np.arctan2(*(path[b] - path[b - 1])[::-1])
        span = 0.5 * (s[b] + s[b - 1]) - 0.5 * (s[a] + s[a + 1])          # between the two segments' midpoints, where their headings hold
        k[i] = abs((h2 - h1 + np.pi) % (2 * np.pi) - np.pi) / max(span, 0.3)
    return k, s


def _along(path, s_path, s):
    """points and tangent headings at arc lengths s on a cleaned path (straight on past its end along the robust end heading)"""
    pts = np.column_stack([np.interp(s, s_path, path[:, 0]), np.interp(s, s_path, path[:, 1])])
    i = np.clip(np.searchsorted(s_path, s, side="right"), 1, len(path) - 1)
    t = path[i] - path[i - 1]; hd = np.arctan2(t[:, 1], t[:, 0])
    over = s > s_path[-1]
    if over.any():
        u = _robust_dir(path)
        if u is not None:
            pts[over] = path[-1] + (s[over] - s_path[-1])[:, None] * u[None]; hd[over] = np.arctan2(u[1], u[0])
        else:
            pts[over] = path[-1]
    return pts, hd


def retime(plan, v0, target, hold=16, a_up=2.0, a_dn=3.0, a_dn_target=None, route=None, start_path=None, lead=None, a_lat=2.0,
           v_cap=20.0, stop_margin=0.5, standing_s=2.0, kind=None, s_cap=None):
    """plan: (N, 2) poses 0.1 s apart, [0] = the car now. v0: the car's speed now. target: the decided speed for the first `hold` steps
    (None = the plan's own): above the plan's speed = speed up (never below the plan), below it = slow down (to as low as `target`,
    with deceleration `a_dn_target` or `a_dn`). route: world polyline ahead (to continue past the plan's end). start_path: a path for a
    START on a standing plan. lead: (gap m at the decision, lead speed) to keep 2 m + 0.5 s v while ahead of the plan.
    s_cap: (SFT D417 rear escape) metres from the car the speed-up may reach - also past the plan's own stop point, never past s_cap unless
    the plan itself goes there (braking at 3 m/s^2 to stop by it).
    kind: "up" (a speed-up: never below the plan) or "down" (a slow-down: may go below the plan); default "down" only when a_dn_target is
    given. While at / behind the plan's position the plan's own braking is followed exactly."""
    plan = np.asarray(plan, np.float64); n = len(plan)
    pc = _clean(plan); sc = _arclen(pc)                      # the plan's progress = its projection on the cleaned path (standing jitter does not add up)
    if len(pc) > 1:
        A, B = pc[:-1], pc[1:]; AB = B - A; L2 = np.maximum((AB ** 2).sum(1), 1e-12); pos = np.zeros(n)
        for i_, q in enumerate(plan):
            t_ = np.clip(((q - A) * AB).sum(1) / L2, 0, 1); d_ = np.hypot(*(A + t_[:, None] * AB - q).T); j_ = int(d_.argmin()); pos[i_] = sc[j_] + t_[j_] * np.sqrt(L2[j_])
    else:
        pos = np.zeros(n)
    S_plan = np.maximum.accumulate(pos); S_plan[0] = 0.0; v_plan = np.diff(S_plan) / DT
    standing = S_plan[min(32, n - 1)] < standing_s
    start = standing and start_path is not None and target is not None and target > 0.5
    if start:
        path_in = np.vstack([plan[:1], np.asarray(start_path, np.float64)]); S_plan = np.zeros(n); v_plan = np.zeros(n - 1)
    else:
        path_in = plan
    ext, ext_kind = extend_path(path_in, route)
    kap, s_ext = _curvature(ext)
    j_stop = None if start else next((i for i in range(n - 1) if v_plan[i] < 0.05 and S_plan[i] > 0.05), None)
    if j_stop is None and not start and v_plan[0] < 0.05:
        j_stop = 0
    s_stop = S_plan[j_stop] if j_stop is not None else None
    if s_cap is not None and s_stop is not None:
        s_stop = max(s_stop, s_cap)                          # an escape may pass the plan's stop point, up to s_cap
    j_resume = None if j_stop is None else next((i for i in range(j_stop + 1, n - 1) if v_plan[i] >= 0.05), None)
    S = np.zeros(n); v = float(max(v0, 0.0)); stopped_by_plan = False; down = a_dn_target if a_dn_target else a_dn
    kind = kind or ("down" if a_dn_target else "up")
    a_plan_max = float(max(0.0, -np.min(np.diff(v_plan) / DT))) if len(v_plan) > 1 else 0.0      # the plan's own hardest braking (between its steps)
    a_stop = max(a_dn, down, a_plan_max)
    mono = np.r_[True, np.diff(S_plan[1:]) > 1e-6]          # strictly increasing positions for the position -> plan speed lookup
    for i in range(1, n):
        vp = v_plan[i - 1]; ahead = S[i - 1] > S_plan[i - 1] + 0.05
        v_pos = float(np.interp(S[i - 1], S_plan[1:][mono], v_plan[mono])) if not start and mono.sum() >= 2 else vp
        if target is None or i > hold:
            tgt = min(vp, v_pos) if ahead else vp
        elif target >= vp or kind == "up":
            tgt = max(target, vp)
            k0 = int(np.searchsorted(s_ext, S[i - 1])); k1 = int(np.searchsorted(s_ext, S[i - 1] + max(2.0 * max(v, tgt), 5.0)))
            km = float(kap[k0:max(k1, k0 + 1)].max()) if k0 < len(kap) else 0.0
            tgt = min(tgt, max(vp, min(v_cap, np.sqrt(a_lat / max(km, 1e-4)))))
        else:
            tgt = max(target, 0.0)
        if lead is not None and ahead:
            g_ = lead[0] - (S[i - 1] - S_plan[i - 1]); want = 2.0 + 0.5 * v
            if g_ < want:
                tgt = min(tgt, max(lead[1] - (want - g_), 0.0))
        if s_cap is not None:                                # stop by s_cap at 3 m/s^2 unless the plan itself is beyond it
            d_ = max(s_cap - S[i - 1], 0.0); aT = 3.0 * DT
            tgt = min(tgt, max(float(-aT + np.sqrt(aT * aT + 6.0 * d_)), vp if S[i - 1] <= S_plan[i - 1] + 0.05 else 0.0))
        standing_now = s_stop is not None and (j_resume is None or i <= j_resume)
        if standing_now:          # cap only while ahead of the plan: following the plan to its own stop is always allowed
            d_ = max(s_stop - stop_margin - S[i - 1], 0.0); aT = a_stop * DT
            cap_stop = float(max(0.0, -aT + np.sqrt(aT * aT + 2.0 * a_stop * d_)))     # discrete-time bound: can still stop by s_stop - margin at a_stop
            tgt = min(tgt, cap_stop if ahead else max(cap_stop, vp))
        if tgt > v:
            v = min(tgt, v + a_up * DT)
        elif not ahead and abs(tgt - vp) <= 1e-9:
            v = max(tgt, v - a_stop * DT)                    # at / behind the plan and following it: down to its speed as hard as the plan itself brakes
        else:
            v = max(tgt, v - (down if kind == "down" else a_stop) * DT)
        S[i] = S[i - 1] + v * DT
        if s_cap is not None and S[i] > max(s_cap, S_plan[i], S[i - 1]):
            S[i] = max(s_cap, S_plan[i], S[i - 1]); v = (S[i] - S[i - 1]) / DT
        if standing_now and S[i] > max(s_stop, S[i - 1], S_plan[i]):
            S[i] = max(s_stop, S[i - 1], S_plan[i]); v = (S[i] - S[i - 1]) / DT; stopped_by_plan = True
    if np.max(np.abs(S - S_plan)) < 0.05:
        return None, None, {"applied": False, "why": "no change"}
    pts, hd = _along(ext, s_ext, S); pts[0] = plan[0]
    info = {"applied": True, "extra_1p6": round(float(S[min(16, n - 1)] - S_plan[min(16, n - 1)]), 2), "extra_3p2": round(float(S[min(32, n - 1)] - S_plan[min(32, n - 1)]), 2),
            "v_max": round(float(np.max(np.diff(S)) / DT), 2), "held_at_plan_stop": stopped_by_plan, "extended_by": ext_kind,
            "past_plan_end_m": round(float(max(S[-1] - (s_ext[-1] if ext_kind == "none" else _arclen(_clean(path_in))[-1]), 0.0)), 2), "start": start,
            "S": S, "S_plan": S_plan}
    return pts, hd, info

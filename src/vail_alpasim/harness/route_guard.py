# SPDX-License-Identifier: Apache-2.0

"""Route guard: pull the outgoing plan sideways toward the received route while the car drifts away from it.

qsel 10-22 (rule "P" confirmed, gradual + lateral-only accepted earlier). Offline basis:
<SFT_ROOT>/analysis/qsel/route_guard/RESULT_triggers.txt (LON-D50 441: catches 22 of 27 good-route lateral failures,
fires in 13 % of passing plans).

Rule P, checked on every outgoing plan (fresh or cached):
    |e| > E  and  sign(p) == sign(e)  and  |p| > |e| + G
  e = signed offset of the car (latest ego pose) from the route, p = signed offset of the plan's pose at +T s.
Correction (only the copy that is sent; the cached plan is never touched): every pose moves along the route normal by
    -sign(d) * min(tau / RAMP, 1) * min(BETA * |d|, CAP)
  with d its own offset and tau its time ahead of now. Timestamps and z stay (speed profile unchanged); headings get the
  same turn as the shifted path's tangent.
Route = the received route messages (rig frame at their timestamp) put in the local frame with the ego pose of the same
timestamp, merged newest-first: a new message replaces the stored route from its first waypoint on. A point counts as
covered only if its projection lies inside the stored route (messages start ~41 m ahead, so the first metres are not).

v2 reach fallback (10-22 15:4x; JM_GUARD_REACH=1): the received route reaches only
~80 m ahead of the car, so above ~26 m/s the +T s pose is never covered and v1 never checks (2 of 18 unfixed failures,
41 of 438 LON-D50 scenes). With REACH=1, only when the car is covered and the +T s pose is not, rule P uses the farthest
plan pose between +TMIN and +T s that the route covers. Whenever the +T s pose is covered, v2 = v1 exactly.
v3 escalation (10-22 17:3x; JM_GUARD_ESC=1): a uniformly
stronger pull doubled the passing plans pushed > 2 m off the human path (4 -> 8 scenes) for +1 rescued failure
(design_strong.py), so the strong pull is used only where the weak one is visibly not enough: rule P has fired for >= ESC_DUR s
without a break, the car's |e| still grew >= ESC_GROW m over the last ESC_WIN s, the route ahead is smooth (heading change over
30 m < ESC_TURN deg, sideways step < ESC_STEP m within 40 m) and |e| <= ESC_EMAX. Once on, it stays while P keeps firing on a
smooth route within ESC_EMAX and |e| is not shrinking (review 17:4x: step 1.0 -> 0.5 m, dur 1.0 -> 1.5 s, grow 0.3 -> 0.4 m). The level moves by ESC_RATE per drive call (0 -> 1 in 0.5 s) and blends BETA/CAP/RAMP toward
ESC_BETA/ESC_CAP/ESC_RAMP. With ESC=0 (default) v3 = v2.
v4 heading gate (10-23; JM_GUARD_HGATE=1): projecting onto the nearest route
segment can pick a later part of a route that loops back (roundabout 0810968d: the car at the entry matched the exit leg 7.6 m
away, running the opposite way, so the guard pulled toward it; U-turn 302c5c99 the same at 10 m). With HGATE=1 a projection
of the car or a plan pose whose nearest route segment runs more than HGATE_DEG from that pose's heading (car: its yaw; plan pose:
the plan's own tangent, the car's yaw where the plan stands still) counts as not covered. The gate only takes checks away: it
never moves a projection to another, farther segment (a first version that did made v4 fire in 5 turn scenes the route did not
reach yet, against the far side of the turn). Route merging is unchanged (a new message's first point lies on the stored route
itself). With HGATE=0 (default) v4 = v3.
v4 turn speed cap (10-23, JM_GUARD_TCAP=1; offline basis guard_v4/screen_turn.py: in the gv3 441, 8 of the 13 turn exits the route
covered had the car >= 1.8x the human's speed there, and the plan went ~3.3 m wide within 2 s, beyond what a sideways pull can
take back): where the stored route ahead of the car bends with a radius <= 1 / TCAP_KMIN, the outgoing plan (after any
sideways shift) is re-timed along its own path so that its speed stays under sqrt(TCAP_ALAT * radius), reached with braking
<= TCAP_ADEC before the bend and never braking harder than TCAP_ABRAKE, never below TCAP_VMIN. Positions move only along the
plan's own path (timestamps, z stay; headings follow the path). Only plans whose +1 s speed drops by >= TCAP_MINCUT change.
v5 turn-follow (10-24; JM_GUARD_TF=1; offline basis
<SFT_ROOT>/analysis/qsel/route_guard/v5/RESULT.md, SFT D327): 13 of G1 225 gv4's 21 turn exits are plans that do not turn at all
while the nav already says LEFT/RIGHT, and neither a sideways pull nor a speed cap makes a straight plan turn. Checked on every
outgoing plan after the sideways shift: the car is covered and within TF_EMAX of the route; along the stored route from the car,
the heading has turned 15 deg at s1 and stays TF_TURN deg or more from the heading at the car 15-25 m past s1 (medians of 5 m
chords, so the ~3 m step a human lane change leaves in the route is not a turn); the plan turns less than TF_RATIO of that over
the same stations; plan and route both reach s1 + 30 m. After TF_PERSIST such calls in a row the turn-follow is on: the plan
sent is moved onto the route (route smoothed over +-3 m, the car's offset merged out over TF_MERGE m) and re-timed along that
path with the plan's own speeds capped at sqrt(TF_ALAT * radius) (braking <= TF_ADEC before bends, never harder than
TF_ABRAKE, cap never below TF_VMIN). It stays on until the car heading is within TF_DONE deg of the route heading after the
turn, the model's own plan turns TF_TAKEOVER of the route turn still ahead, the car is more than TF_EMAX_ON m off the route or
not covered, or the car is TF_SPAN m past the turn start. Only the copy sent changes; with TF=0 (default) v5 = v4.
v5b options (10-24 17:1x, after the kinematic check route_guard/v5/tf_sim.py; defaults keep v5): TF_NAV=1
turns on only while the latest inference's prompt announced that very turn (the nav reads the same route, so this drops only
route turns the nav itself rejects); TF_RELEASE=ahead hands back only when the stored route turns less than TF_HOLD_TURN deg over
the next 20 m and the car heading is within TF_DONE deg of the route there (v5 handed back at 15 deg off the post-turn heading,
and a straight plan from there drifts ~4 m in 15 m); TF_TMAX > 0 turns on only within TF_TMAX s of the session's first drive
call (in the 441 and val182 replays every turn-on after 14 s was useless: too late, or a route extended past the end of the
human's recording, which the route messages cannot show). These options only change when it turns on or off and how fast it
turns, never the path it follows. v5c option TF_DMAX > 0 (10-24 17:3x): no turn-on while braking to the bend's speed cap from
the plan's current speed would need more than TF_DMAX m/s^2 (the three kinematic-check collisions came from turns forced 2-5 m
short of a bend at 8-11 m/s). v5d options (10-24 20:4x, after the v5c closed loop turned two failing scenes' lane exits into
offroads): TF_VMAX > 0: no turn-on while the plan speed at +1 s is
above TF_VMAX (the turn-follow is for junction turns; d1ba973a's 57 deg bend at 17.7 m/s was fixed, then the car went offroad on
a later high-speed curve); TF_CLAMP > 0: for TF_CLAMP_S s after a hand-back on "model", plan poses up to +3 s may not move further
than max(TF_CLAMP, the car's offset) from the stored route (abd45a30: the model's first plans after the hand-back swung 5.7-7.2 m
to the right, past the lane the human took, and the car went offroad). Neither changes a v5c drive whose plans stay inside.
v5e options (10-24 21:2x, after the v5d closed loop: abd45a30 still offroad, val182 1f3816e3 a gv4 pass turned offroad; same user
request; route_guard/v5/RESULT.md section 11): both only drop trigger calls, so they never start a turn-follow v5d would not start.
TF_BEND > 0: no trigger while the plan already bends TF_BEND deg or more toward the route's turn (the turn-follow is for plans
that do not turn; 1f3816e3's plan bent 13-15 deg with the human's curve while the route, past the end of the human's recording,
jumped onto a -104 deg lane). TF_COC = 1: no trigger while the latest CoC nudges to the side opposite the route's turn ("Nudge
right ..." before a left turn: the model is keeping away from something on the side the turn goes to; abd45a30 said "Nudge right
due to an oncoming car encroaching into our lane" from its first inference, the forced left turn met it and the car went offroad
avoiding it). The CoC is read from the drive response's debug info (fresh inferences carry reasoning_text; cached calls keep the
last one).
v5f blind-zone turn-follow (10-26, target gv5e + fv2c; plan <HOME>/guard_next_1025/REPORT.md candidate 1; JM_GUARD_TF_BLIND=1): the route messages start
~42 m ahead, so a junction turn right after a stop line lies before the stored route and v5e cannot act (15 of gv4's turn failures
never had the car covered in the 8 s before the failure). While the car has not reached the start of the stored route (it lies
more than 0.5 m behind the route's first point along the route's first 5 m, 2 m to TF_BLIND_GAP m away) and no turn-follow is on,
the turn-follow trigger is evaluated on a virtual route: TF_BLIND_BACK m straight behind the car, a connector from the car pose
to the route's first point arriving with the route's first direction (straight - arc of radius TF_BLIND_R - straight when that
fits, else a cubic Hermite; the same construction as nav/tracker_fsm6.connector), then the stored route. All v5e trigger rules,
blocks (bend, nudge), limits (TMAX, DMAX, VMAX) and the following itself are unchanged; once on, the virtual route is kept for
that turn-follow until it hands back. With TF_BLIND=0 (default) v5f = v5e.
Env: JM_ROUTE_GUARD = off (default: nothing changes) | shadow (compute + log, plan unchanged) | on;
     JM_GUARD_E 0.4, JM_GUARD_G 0.3, JM_GUARD_T 3.0, JM_GUARD_BETA 0.5, JM_GUARD_CAP 0.5, JM_GUARD_RAMP 3.0,
     JM_GUARD_REACH 0 (v1) | 1 (v2 fallback), JM_GUARD_TMIN 1.5,
     JM_GUARD_ESC 0 | 1 (v3), ESC_DUR 1.5, ESC_GROW 0.4, ESC_WIN 2.0, ESC_TURN 20, ESC_STEP 0.5, ESC_EMAX 1.5,
     ESC_BETA 0.8, ESC_CAP 1.0, ESC_RAMP 1.5, ESC_RATE 0.2 (all JM_GUARD_ prefixed),
     JM_GUARD_HGATE 0 | 1 (v4), JM_GUARD_HGATE_DEG 90,
     JM_GUARD_TCAP 0 | 1 (v4), TCAP_ALAT 2.5, TCAP_KMIN 0.02, TCAP_ADEC 2.0, TCAP_ABRAKE 3.0, TCAP_VMIN 3.0, TCAP_MINCUT 0.5,
     JM_GUARD_TF 0 | 1 (v5), TF_EMAX 2.0, TF_TURN 45, TF_RATIO 0.25, TF_PERSIST 5, TF_MERGE 15, TF_ALAT 3.0, TF_ADEC 2.0,
     TF_ABRAKE 3.0, TF_VMIN 2.0, TF_DONE 15, TF_TAKEOVER 0.6, TF_EMAX_ON 3.0, TF_SPAN 60,
     TF_NAV 0 | 1 (v5b), TF_RELEASE post | ahead (v5b), TF_HOLD_TURN 10, TF_TMAX 0 (v5b), TF_DMAX 0 (v5c), TF_VMAX 0, TF_CLAMP 0, TF_CLAMP_S 4 (v5d),
     TF_BEND 0, TF_COC 0 | 1 (v5e), TF_BLIND 0 | 1, TF_BLIND_R 14, TF_BLIND_GAP 60, TF_BLIND_BACK 2 (v5f)
     (all JM_GUARD_ prefixed).
Log: route-guard.jsonl beside the B858 audit file (one line per drive call while a route is stored).
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from .types import Pose2D, RouteObservation

MARGIN_M = 0.5
_NUDGE = re.compile(r"\s*nudge\s+(?:slightly\s+)?(?:to\s+the\s+)?(left|right)\b", re.IGNORECASE)   # v5e TF_COC


def _f(name: str, default: float) -> float:
    value = os.environ.get(name, "")
    return float(value) if value.strip() else default


def guard_mode() -> str:
    mode = os.environ.get("JM_ROUTE_GUARD", "off").strip().lower() or "off"
    if mode not in ("off", "shadow", "on"):
        raise ValueError(f"JM_ROUTE_GUARD must be off, shadow or on, got {mode!r}")
    return mode


def _dedupe(points: np.ndarray) -> np.ndarray:
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 2:
        return points
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.hypot(*np.diff(points, axis=0).T) > 1e-3
    return points[keep]


class Polyline:
    def __init__(self, points: np.ndarray) -> None:
        self.p = np.asarray(points, dtype=np.float64)
        self.d = np.diff(self.p, axis=0)
        self.seg_len = np.hypot(self.d[:, 0], self.d[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])

    @property
    def length(self) -> float:
        return float(self.cum[-1])

    def project(self, q: np.ndarray, heading: float | None = None, min_cos: float = 0.0) -> tuple[float, float, np.ndarray]:
        """(station, signed offset (left +), unit left normal of the nearest segment); with a heading (v4), a nearest segment
        whose direction is not within acos(min_cos) of it gives station -1 (not covered)"""
        a = self.p[:-1]
        len2 = np.maximum(self.seg_len ** 2, 1e-12)
        t = np.clip(((q - a) * self.d).sum(axis=1) / len2, 0.0, 1.0)
        c = a + self.d * t[:, None]
        dist = np.hypot(q[0] - c[:, 0], q[1] - c[:, 1])
        i = int(np.argmin(dist))
        if heading is not None and float(self.d[i] @ np.array([math.cos(heading), math.sin(heading)])) <= min_cos * max(float(self.seg_len[i]), 1e-12):
            return -1.0, 0.0, np.zeros(2)
        station = float(self.cum[i] + t[i] * self.seg_len[i])
        dx, dy = self.d[i]
        cross = dx * (q[1] - a[i, 1]) - dy * (q[0] - a[i, 0])
        normal = np.array([-dy, dx]) / max(float(self.seg_len[i]), 1e-9)
        return station, float(dist[i] if cross >= 0.0 else -dist[i]), normal

    def covers(self, station: float) -> bool:
        return MARGIN_M < station < self.length - MARGIN_M

    def shape_ahead(self, station: float) -> tuple[float, float]:
        """heading change over the next 30 m (deg) and the largest sideways step from any 15 m chord within the next 40 m"""
        ss = np.arange(station, min(station + 40.0, self.length), 1.0)
        if len(ss) < 4:
            return 0.0, 0.0
        pts = np.column_stack([np.interp(ss, self.cum, self.p[:, 0]), np.interp(ss, self.cum, self.p[:, 1])])
        h = np.unwrap(np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0])))
        turn = abs(math.degrees(h[min(30, len(h) - 1)] - h[0]))
        step = 0.0
        for i in range(0, max(len(pts) - 15, 1), 3):
            a, b = pts[i], pts[min(i + 15, len(pts) - 1)]
            c = b - a
            n = math.hypot(c[0], c[1])
            if n < 1.0:
                continue
            dev = np.abs((pts[i:i + 16] - a) @ np.array([-c[1], c[0]]) / n)
            step = max(step, float(dev.max()))
        return turn, step


class _GuardSession:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.poses: OrderedDict[int, Pose2D] = OrderedDict()
        self.pending: OrderedDict[int, RouteObservation] = OrderedDict()
        self.route: Polyline | None = None
        self.last_route_us = -1
        self.latest_pose: Pose2D | None = None
        self.fire_since_us: int | None = None     # v3 escalation state
        self.last_fire_us: int | None = None
        self.e_hist: list[tuple[int, float]] = []
        self.esc = 0.0
        self.tf_n = 0                             # v5 turn-follow: trigger calls in a row, on/off, the turn being followed
        self.tf_on = False
        self.tf_post = 0.0                        # route heading after the turn (local frame, rad)
        self.tf_end = 0.0                         # route station past which the turn-follow ends
        self.tf_s1 = 0.0                          # v5b: route station where the followed turn starts
        self.tf_t0: int | None = None             # v5b: the session's first drive call (TF_TMAX)
        self.tf_clamp_until = 0                   # v5d: end of the sideways clamp after a hand-back on "model" (us)
        self.tf_nudge: str | None = None          # v5e: "left" / "right" when the latest CoC is a nudge to that side
        self.tf_route: Polyline | None = None     # v5f: the virtual route a blind-zone turn-follow follows while it is on
        self.tf_blind_s0 = 0.0                    # v5g: station of the stored route's first point on that virtual route

    def submit_pose(self, pose: Pose2D) -> None:
        with self.lock:
            self.poses[int(pose.timestamp_us)] = pose
            while len(self.poses) > 512:
                self.poses.popitem(last=False)
            if self.latest_pose is None or pose.timestamp_us >= self.latest_pose.timestamp_us:
                self.latest_pose = pose
            route = self.pending.pop(int(pose.timestamp_us), None)
            if route is not None:
                self._merge(route, pose)

    def submit_route(self, route: RouteObservation) -> None:
        with self.lock:
            pose = self.poses.get(int(route.timestamp_us))
            if pose is not None:
                self._merge(route, pose)
            else:
                self.pending[int(route.timestamp_us)] = route
                while len(self.pending) > 128:
                    self.pending.popitem(last=False)

    def _merge(self, route: RouteObservation, pose: Pose2D) -> None:
        if int(route.timestamp_us) <= self.last_route_us:
            return
        rig = np.asarray(route.waypoints_in_rig, dtype=np.float64).reshape(-1, 2)
        c, s = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
        local = _dedupe(np.column_stack([pose.x + c * rig[:, 0] - s * rig[:, 1], pose.y + s * rig[:, 0] + c * rig[:, 1]]))
        if len(local) < 2:
            return
        self.last_route_us = int(route.timestamp_us)
        if self.route is None:
            self.route = Polyline(local)
            return
        station, _, _ = self.route.project(local[0])
        keep = self.route.p[self.route.cum < station - 1e-6]
        merged = _dedupe(np.vstack([keep, local]))
        if len(merged) >= 2:
            self.route = Polyline(merged)


class RouteGuard:
    def __init__(self) -> None:
        self.mode = guard_mode()
        self.e_min = _f("JM_GUARD_E", 0.4)
        self.grow = _f("JM_GUARD_G", 0.3)
        self.t_check_s = _f("JM_GUARD_T", 3.0)
        self.beta = _f("JM_GUARD_BETA", 0.5)
        self.cap = _f("JM_GUARD_CAP", 0.5)
        self.ramp_s = _f("JM_GUARD_RAMP", 3.0)
        self.reach = _f("JM_GUARD_REACH", 0.0) > 0.5
        self.t_min_s = _f("JM_GUARD_TMIN", 1.5)
        self.esc_on = _f("JM_GUARD_ESC", 0.0) > 0.5
        self.esc_dur_s = _f("JM_GUARD_ESC_DUR", 1.5)
        self.esc_grow = _f("JM_GUARD_ESC_GROW", 0.4)
        self.esc_win_s = _f("JM_GUARD_ESC_WIN", 2.0)
        self.esc_turn = _f("JM_GUARD_ESC_TURN", 20.0)
        self.esc_step = _f("JM_GUARD_ESC_STEP", 0.5)
        self.esc_emax = _f("JM_GUARD_ESC_EMAX", 1.5)
        self.esc_beta = _f("JM_GUARD_ESC_BETA", 0.8)
        self.esc_cap = _f("JM_GUARD_ESC_CAP", 1.0)
        self.esc_ramp = _f("JM_GUARD_ESC_RAMP", 1.5)
        self.esc_rate = _f("JM_GUARD_ESC_RATE", 0.2)
        self.hgate = _f("JM_GUARD_HGATE", 0.0) > 0.5
        self.hgate_cos = math.cos(math.radians(_f("JM_GUARD_HGATE_DEG", 90.0)))
        self.tcap = _f("JM_GUARD_TCAP", 0.0) > 0.5
        self.tcap_alat = _f("JM_GUARD_TCAP_ALAT", 2.5)
        self.tcap_kmin = _f("JM_GUARD_TCAP_KMIN", 0.02)
        self.tcap_adec = _f("JM_GUARD_TCAP_ADEC", 2.0)
        self.tcap_abrake = _f("JM_GUARD_TCAP_ABRAKE", 3.0)
        self.tcap_vmin = _f("JM_GUARD_TCAP_VMIN", 3.0)
        self.tcap_mincut = _f("JM_GUARD_TCAP_MINCUT", 0.5)
        self.tf = _f("JM_GUARD_TF", 0.0) > 0.5
        self.tf_emax = _f("JM_GUARD_TF_EMAX", 2.0)
        self.tf_turn = math.radians(_f("JM_GUARD_TF_TURN", 45.0))
        self.tf_ratio = _f("JM_GUARD_TF_RATIO", 0.25)
        self.tf_persist = int(_f("JM_GUARD_TF_PERSIST", 5.0))
        self.tf_merge = _f("JM_GUARD_TF_MERGE", 15.0)
        self.tf_alat = _f("JM_GUARD_TF_ALAT", 3.0)
        self.tf_adec = _f("JM_GUARD_TF_ADEC", 2.0)
        self.tf_abrake = _f("JM_GUARD_TF_ABRAKE", 3.0)
        self.tf_vmin = _f("JM_GUARD_TF_VMIN", 2.0)
        self.tf_done = math.radians(_f("JM_GUARD_TF_DONE", 15.0))
        self.tf_takeover = _f("JM_GUARD_TF_TAKEOVER", 0.6)
        self.tf_emax_on = _f("JM_GUARD_TF_EMAX_ON", 3.0)
        self.tf_span = _f("JM_GUARD_TF_SPAN", 60.0)
        self.tf_nav = _f("JM_GUARD_TF_NAV", 0.0) > 0.5                # v5b options (defaults = v5)
        self.tf_release_ahead = os.environ.get("JM_GUARD_TF_RELEASE", "post").strip().lower() == "ahead"
        self.tf_hold_turn = math.radians(_f("JM_GUARD_TF_HOLD_TURN", 10.0))
        self.tf_tmax = _f("JM_GUARD_TF_TMAX", 0.0)                   # s after the first drive call; 0 = no limit
        self.tf_dmax = _f("JM_GUARD_TF_DMAX", 0.0)                   # v5c: m/s^2 braking a turn-on may need; 0 = no limit
        self.tf_vmax = _f("JM_GUARD_TF_VMAX", 0.0)                   # v5d: no turn-on above this plan speed at +1 s; 0 = no limit
        self.tf_clamp = _f("JM_GUARD_TF_CLAMP", 0.0)                 # v5d: m, sideways clamp after a hand-back on "model"; 0 = off
        self.tf_clamp_s = _f("JM_GUARD_TF_CLAMP_S", 4.0)
        self.tf_bend = math.radians(_f("JM_GUARD_TF_BEND", 0.0))     # v5e: no trigger while the plan bends this much toward the turn
        self.tf_coc = _f("JM_GUARD_TF_COC", 0.0) > 0.5                # v5e: no trigger while the latest CoC nudges away from the turn
        self.tf_blind = _f("JM_GUARD_TF_BLIND", 0.0) > 0.5            # v5f: trigger on a virtual route before the stored one starts
        self.tf_blind_r = _f("JM_GUARD_TF_BLIND_R", 14.0)            # v5f: connector arc radius (m)
        self.tf_blind_gap = _f("JM_GUARD_TF_BLIND_GAP", 60.0)        # v5f: farthest route start from the car (m)
        self.tf_blind_back = _f("JM_GUARD_TF_BLIND_BACK", 2.0)       # v5f: straight stretch behind the car (m)
        self.tf_blind_mingap = _f("JM_GUARD_TF_BLIND_MINGAP", 2.0)   # v5g: nearest route start from the car (m); 2 = v5f
        self.tf_blind_hold = _f("JM_GUARD_TF_BLIND_HOLD", 0.0) > 0.5  # v5g: no hand-back on "model" before the route start
        self.tf_extend = _f("JM_GUARD_TF_EXTEND", 0.0) > 0.5            # 10-27: measure a short plan continued straight on
        self.tf_blind_agree = _f("JM_GUARD_TF_BLIND_AGREE", 0.0)      # v5g: before the route start, hand back on "model" only
                                                                     # when the plan is within this many m of the followed path; 0 = off
        self._sessions: dict[str, _GuardSession] = {}
        self._lock = threading.RLock()
        audit = Path(os.environ.get("JM_COC_Q_AUDIT_PATH", "/tmp/jm-w8-driver/b858-q3-audit.jsonl")).expanduser()
        self._log_path = audit.parent / "route-guard.jsonl"
        self._log_lock = threading.Lock()
        if self.mode != "off":
            self._log({"event": "route_guard_config", "mode": self.mode, "E": self.e_min, "G": self.grow,
                       "T": self.t_check_s, "BETA": self.beta, "CAP": self.cap, "RAMP": self.ramp_s,
                       "REACH": int(self.reach), "TMIN": self.t_min_s, "ESC": int(self.esc_on), "HGATE": int(self.hgate),
                       **({"HGATE_DEG": round(math.degrees(math.acos(self.hgate_cos)), 3)} if self.hgate else {}),
                       "TCAP": int(self.tcap),
                       **({"TCAP_ALAT": self.tcap_alat, "TCAP_KMIN": self.tcap_kmin, "TCAP_ADEC": self.tcap_adec,
                           "TCAP_ABRAKE": self.tcap_abrake, "TCAP_VMIN": self.tcap_vmin, "TCAP_MINCUT": self.tcap_mincut} if self.tcap else {}),
                       **({"TF": 1, "TF_EMAX": self.tf_emax, "TF_TURN": round(math.degrees(self.tf_turn), 3), "TF_RATIO": self.tf_ratio,
                           "TF_PERSIST": self.tf_persist, "TF_MERGE": self.tf_merge, "TF_ALAT": self.tf_alat, "TF_ADEC": self.tf_adec,
                           "TF_ABRAKE": self.tf_abrake, "TF_VMIN": self.tf_vmin, "TF_DONE": round(math.degrees(self.tf_done), 3),
                           "TF_TAKEOVER": self.tf_takeover, "TF_EMAX_ON": self.tf_emax_on, "TF_SPAN": self.tf_span,
                           "TF_NAV": int(self.tf_nav), "TF_RELEASE": "ahead" if self.tf_release_ahead else "post",
                           "TF_HOLD_TURN": round(math.degrees(self.tf_hold_turn), 3), "TF_TMAX": self.tf_tmax, "TF_DMAX": self.tf_dmax,
                           "TF_VMAX": self.tf_vmax, "TF_CLAMP": self.tf_clamp, "TF_CLAMP_S": self.tf_clamp_s,
                           "TF_BEND": round(math.degrees(self.tf_bend), 3), "TF_COC": int(self.tf_coc)} if self.tf else {}),
                       **({"ESC_DUR": self.esc_dur_s, "ESC_GROW": self.esc_grow, "ESC_WIN": self.esc_win_s, "ESC_TURN": self.esc_turn,
                           "ESC_STEP": self.esc_step, "ESC_EMAX": self.esc_emax, "ESC_BETA": self.esc_beta, "ESC_CAP": self.esc_cap,
                           "ESC_RAMP": self.esc_ramp, "ESC_RATE": self.esc_rate} if self.esc_on else {})})

    @property
    def active(self) -> bool:
        return self.mode != "off"

    def _log(self, record: dict[str, Any]) -> None:
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_lock, self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        except OSError:
            pass

    def start(self, session_uuid: str) -> None:
        with self._lock:
            self._sessions[str(session_uuid)] = _GuardSession()

    def close(self, session_uuid: str) -> None:
        with self._lock:
            self._sessions.pop(str(session_uuid), None)

    def _session(self, session_uuid: str) -> _GuardSession | None:
        with self._lock:
            return self._sessions.get(str(session_uuid))

    def submit_pose(self, session_uuid: str, pose: Pose2D) -> None:
        s = self._session(session_uuid)
        if s is not None:
            s.submit_pose(pose)

    def submit_route(self, session_uuid: str, route: RouteObservation) -> None:
        s = self._session(session_uuid)
        if s is not None:
            s.submit_route(route)

    def check(self, session_uuid: str, now_us: int, times_us: np.ndarray, xy: np.ndarray) -> dict[str, Any] | None:
        """Rule P on a plan (times, local xy). None when no route covers the car or the +T s point."""
        s = self._session(session_uuid)
        if s is None:
            return None
        with s.lock:
            route, car = s.route, s.latest_pose
        if route is None or car is None or len(xy) < 2:
            return None
        hd = _tangent_yaws(xy, car.yaw_rad) if self.hgate else None
        sc, e, _ = self._project(route, car.xy, car.yaw_rad)
        k = min(int(np.searchsorted(times_us, now_us + int(self.t_check_s * 1e6))), len(xy) - 1)
        s3, p, _ = self._project(route, xy[k], hd[k] if hd is not None else None)
        fallback = False
        if self.reach and route.covers(sc) and not route.covers(s3):
            kmin = int(np.searchsorted(times_us, now_us + int(self.t_min_s * 1e6)))
            for j in range(k - 1, kmin - 1, -1):
                sj, pj, _ = self._project(route, xy[j], hd[j] if hd is not None else None)
                if route.covers(sj):
                    k, s3, p, fallback = j, sj, pj, True
                    break
        if not (route.covers(sc) and route.covers(s3)):
            return {"route": route, "e": e, "p": p, "fire": False, "covered": False}
        fire = abs(e) > self.e_min and np.sign(p) == np.sign(e) and abs(p) > abs(e) + self.grow
        out = {"route": route, "e": e, "p": p, "fire": bool(fire), "covered": True, "headings": hd}
        if fallback:
            out["t_ahead"] = (int(times_us[k]) - now_us) / 1e6
        if self.esc_on:
            out.update(self._escalate(s, route, sc, e, bool(fire), now_us))
        return out

    def _project(self, route: Polyline, q: np.ndarray, heading: float | None) -> tuple[float, float, np.ndarray]:
        """v4: the heading gate when on (heading None = no gate)"""
        if not self.hgate or heading is None:
            return route.project(q)
        return route.project(q, heading, self.hgate_cos)

    def speed_cap(self, session_uuid: str, now_us: int, times_us: np.ndarray, xy: np.ndarray) -> dict[str, Any] | None:
        """v4 TCAP: the plan re-timed under the turn speed cap, or None when the cap does not bind (see the module notes)"""
        s = self._session(session_uuid)
        if s is None or len(xy) < 4:
            return None
        with s.lock:
            route, car = s.route, s.latest_pose
        if route is None or car is None:
            return None
        sc, _, _ = self._project(route, car.xy, car.yaw_rad)
        if not route.covers(sc):
            return None
        prof = _cap_profile(route, sc, self.tcap_alat, self.tcap_kmin, self.tcap_adec, self.tcap_vmin)
        if prof is None:
            return None
        ss, vcap = prof
        tau = (np.asarray(times_us, dtype=np.int64) - now_us) / 1e6
        dt = np.diff(tau)
        if (dt <= 0).any():
            return None
        seg = np.hypot(*np.diff(xy, axis=0).T)
        S = np.concatenate([[0.0], np.cumsum(seg)])
        vo = seg / dt
        Sn = S.copy()
        vprev = vo[0]
        for i in range(len(dt)):
            st = sc + (Sn[i] - S[0])
            vc = float(np.interp(st, ss, vcap)) if st <= ss[-1] else math.inf
            vi = max(min(vo[i], vc), vprev - self.tcap_abrake * dt[i], 0.0)
            Sn[i + 1] = Sn[i] + vi * dt[i]
            vprev = vi
        k1 = int(np.searchsorted(tau, 1.0))
        if k1 >= len(dt):
            return None
        v1, v1n = float(vo[k1]), float((Sn[k1 + 1] - Sn[k1]) / dt[k1])
        if v1 - v1n < self.tcap_mincut:
            return None
        new_xy = np.column_stack([np.interp(Sn, S, xy[:, 0]), np.interp(Sn, S, xy[:, 1])])
        return {"xy": new_xy, "v1": v1, "v1_cap": v1n, "back_max": float((S - Sn).max())}

    def turn_follow(self, session_uuid: str, now_us: int, times_us: np.ndarray, xy: np.ndarray,
                    nav: str | None = None) -> dict[str, Any] | None:
        """v5: update the turn-follow state with this outgoing plan (local xy, after any sideways shift). None when it does
        nothing; else {"rec": log fields, "xy": the positions to send, or None when it is not following on this call}.
        nav (v5b, TF_NAV=1): "left" / "right" when the latest inference's prompt announced that turn, else None."""
        s = self._session(session_uuid)
        if s is None or len(xy) < 12:
            return None
        with s.lock:
            route, car = s.route, s.latest_pose
        if route is None or car is None:
            return None
        with s.lock:
            frozen = s.tf_route if s.tf_on else None
        blind = frozen is not None
        if blind:   # v5f: a blind-zone turn-follow keeps its virtual route until it hands back
            route = frozen
        sc, e, _ = self._project(route, car.xy, car.yaw_rad)
        covered = route.covers(sc)
        if self.tf_blind and not blind and not covered and not s.tf_on:
            virt = _blind_route(route, car, self.tf_blind_r, self.tf_blind_gap, self.tf_blind_back, self.tf_blind_mingap)
            if virt is not None:
                blind_s0 = float(virt.project(route.p[0])[0])
                route, blind = virt, True
                sc, e, _ = self._project(route, car.xy, car.yaw_rad)
                covered = route.covers(sc)
        xy_m = xy
        dt_m = (int(times_us[1]) - int(times_us[0])) / 1e6 if len(times_us) > 1 else 0.0
        v_m = float(np.hypot(*(xy[1] - xy[0])) / dt_m) if dt_m > 0 else 0.0
        if self.tf_extend and covered and v_m >= 2.0:   # 10-27: a slowing plan (car still moving) is too short to measure;
                                                          # continue it straight on (a standing car is left to RB's start)
            keep = np.concatenate([[True], np.hypot(*np.diff(xy, axis=0).T) > 0.05])
            pts = xy[keep]
            span = float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0
            if span < 70.0:
                hd = math.atan2(pts[-1, 1] - pts[-2, 1], pts[-1, 0] - pts[-2, 0]) if (len(pts) > 1 and span > 1.0) else car.yaw_rad
                ext = pts[-1] + np.outer(np.arange(1.0, 70.0 - span + 1.0, 1.0), [math.cos(hd), math.sin(hd)])
                xy_m = np.vstack([pts, ext])
        m = _tf_measure(route, sc, xy_m) if covered else None
        rec: dict[str, Any] = {"tf_blind": 1} if blind else {}
        with s.lock:
            if s.tf_on:
                why = None
                ahead = (_tf_turn_ahead(route, sc, 20.0) if self.tf_release_ahead and covered and sc >= s.tf_s1 + 5.0
                         else None)   # only once the car is 5 m into the turn (a turn still > 20 m ahead looks straight too)
                if not covered or abs(e) > self.tf_emax_on or sc > s.tf_end:
                    why = "lost"
                elif not self.tf_release_ahead and abs(_wrap(car.yaw_rad - s.tf_post)) <= self.tf_done:
                    why = "done"
                elif ahead is not None and abs(ahead[0]) < self.tf_hold_turn and abs(_wrap(car.yaw_rad - ahead[1])) <= self.tf_done:
                    why = "done"
                elif (m is not None and abs(m["dh_r"]) >= math.radians(15.0) and m["dh_p"] / m["dh_r"] >= self.tf_takeover
                      and not (self.tf_blind_hold and blind and sc < s.tf_blind_s0)   # v5g: hold until the route start
                      and not (self.tf_blind_agree > 0.0 and blind and sc < s.tf_blind_s0
                               and _plan_gap(route, sc, e, xy, self.tf_merge) > self.tf_blind_agree)):
                    why = "model"
                if why is not None:
                    s.tf_on, s.tf_n, s.tf_route = False, 0, None
                    if why == "model" and self.tf_clamp > 0.0:
                        s.tf_clamp_until = int(now_us) + int(self.tf_clamp_s * 1e6)
                    return {"rec": {**rec, "tf_off": why}, "xy": None}
            else:
                if s.tf_t0 is None:
                    s.tf_t0 = int(now_us)
                late = self.tf_tmax > 0.0 and (int(now_us) - s.tf_t0) / 1e6 >= self.tf_tmax
                trig = (not late and covered and m is not None and abs(e) <= self.tf_emax and abs(m["dh_r"]) >= self.tf_turn
                        and m["dh_p"] / m["dh_r"] < self.tf_ratio
                        and (not self.tf_nav or nav == ("left" if m["dh_r"] > 0 else "right")))
                block = None
                if trig and self.tf_bend > 0.0 and m["dh_p"] * math.copysign(1.0, m["dh_r"]) >= self.tf_bend:
                    block = "bend"    # v5e: the plan already bends that way, so it is not a plan that does not turn
                elif trig and self.tf_coc and s.tf_nudge is not None and s.tf_nudge != ("left" if m["dh_r"] > 0 else "right"):
                    block = "nudge"   # v5e: the latest CoC keeps away from the side the route turns to
                s.tf_n = s.tf_n + 1 if trig and block is None else 0
                if block is not None:
                    return {"rec": {**rec, "tf_block": block}, "xy": None}
                if s.tf_n < self.tf_persist:
                    return {"rec": {**rec, "tf_n": s.tf_n}, "xy": None} if s.tf_n else None
                if self.tf_dmax > 0.0:   # v5c: a bend that needs harder braking than TF_DMAX is too close to force; keep counting
                    dt0 = (int(times_us[1]) - int(times_us[0])) / 1e6
                    v0 = float(np.hypot(*(xy[1] - xy[0])) / dt0) if dt0 > 0 else 0.0
                    path0 = _tf_path(route, sc, e, xy[0], self.tf_merge, float(np.hypot(*np.diff(xy, axis=0).T).sum()) + 5.0)
                    need = _tf_need_decel(path0, v0, self.tf_alat, self.tf_vmin)
                    if need > self.tf_dmax:
                        return {"rec": {**rec, "tf_n": s.tf_n, "tf_late": round(need, 2)}, "xy": None}
                if self.tf_vmax > 0.0:   # v5d: junction turns only; a faster bend is a road curve the turn-follow is not for
                    tau0 = (np.asarray(times_us, dtype=np.int64) - now_us) / 1e6
                    v0s = np.hypot(*np.diff(xy, axis=0).T) / np.maximum(np.diff(tau0), 1e-3)
                    v1 = float(v0s[min(int(np.searchsorted(tau0, 1.0)), len(v0s) - 1)])
                    if v1 > self.tf_vmax:
                        return {"rec": {**rec, "tf_n": s.tf_n, "tf_fast": round(v1, 2)}, "xy": None}
                s.tf_on, s.tf_post, s.tf_end, s.tf_s1 = True, m["post"], sc + m["s1"] + self.tf_span, sc + m["s1"]
                s.tf_route = route if blind else None
                s.tf_blind_s0 = blind_s0 if blind else 0.0
                rec["tf_start"] = {"s1": round(m["s1"], 1), "dh_r": round(math.degrees(m["dh_r"]), 1),
                                   "dh_p": round(math.degrees(m["dh_p"]), 1)}
        tau = (np.asarray(times_us, dtype=np.int64) - now_us) / 1e6
        dt = np.diff(tau)
        if (dt <= 0).any():
            return {"rec": {**rec, "tf_skip": "times"}, "xy": None}
        seg = np.hypot(*np.diff(xy, axis=0).T)
        v = seg / dt
        path = _tf_path(route, sc, e, xy[0], self.tf_merge, float(seg.sum()) + 5.0)
        new_xy, v1n = _tf_retime(path, tau, v, self.tf_alat, self.tf_adec, self.tf_abrake, self.tf_vmin)
        k1 = min(int(np.searchsorted(tau, 1.0)), len(v) - 1)
        rec["tf"] = {"e": round(e, 2), "v1": round(float(v[k1]), 2), "v1_tf": round(v1n, 2),
                     "move": round(float(np.hypot(*(new_xy - xy).T).max()), 2)}
        return {"rec": rec, "xy": new_xy}

    def _escalate(self, s: _GuardSession, route: Polyline, sc: float, e: float, fire: bool, now_us: int) -> dict[str, Any]:
        """v3: update the escalation level (0..1) of this session; see the module notes."""
        with s.lock:
            s.e_hist.append((now_us, abs(e)))
            while s.e_hist and s.e_hist[0][0] < now_us - int((self.esc_win_s + 1.0) * 1e6):
                s.e_hist.pop(0)
            if fire:
                s.fire_since_us = now_us if s.fire_since_us is None else s.fire_since_us
                s.last_fire_us = now_us
            elif s.last_fire_us is None or now_us - s.last_fire_us > 500_000:
                s.fire_since_us = None
            past = [a for t, a in s.e_hist if t <= now_us - int(self.esc_win_s * 1e6)]
            growth = abs(e) - past[-1] if past else 0.0
            turn, step = route.shape_ahead(sc)
            smooth_near = turn < self.esc_turn and step < self.esc_step and abs(e) <= self.esc_emax
            lasting = s.fire_since_us is not None and now_us - s.fire_since_us >= int(self.esc_dur_s * 1e6)
            # stays on only while the car is not coming back (growth >= 0); review 10-22 17:4x: 403d558a kept it on while |e| shrank
            target = fire and smooth_near and ((lasting and growth >= self.esc_grow) or (s.esc > 0.0 and growth >= 0.0))
            s.esc = min(1.0, s.esc + self.esc_rate) if target else max(0.0, s.esc - self.esc_rate)
            return {"esc": s.esc, "growth": growth, "turn": turn, "step": step}

    def shift(self, route: Polyline, now_us: int, times_us: np.ndarray, xy: np.ndarray, esc: float = 0.0,
              headings: np.ndarray | None = None) -> np.ndarray:
        """Sideways shift (N x 2) of every pose toward the route (v3: strength blended toward the escalated one by esc)."""
        beta = self.beta + esc * (self.esc_beta - self.beta)
        cap = self.cap + esc * (self.esc_cap - self.cap)
        ramp = self.ramp_s + esc * (self.esc_ramp - self.ramp_s)
        out = np.zeros_like(xy)
        last = np.zeros(2)
        for i, (t, q) in enumerate(zip(times_us, xy)):
            tau = (int(t) - now_us) / 1e6
            if tau <= 0.0:
                continue
            station, d, normal = self._project(route, q, headings[i] if headings is not None else None)
            if route.covers(station):
                last = -math.copysign(1.0, d) * min(tau / ramp, 1.0) * min(beta * abs(d), cap) * normal
            out[i] = last
        return out

    def note_coc(self, session_uuid: str, text: str | None) -> None:
        """v5e (TF_COC): remember the side the latest CoC nudges to ("left" / "right"; None when the latest CoC is not a nudge).
        A call without a CoC (cached plan) keeps the last one."""
        if not text:
            return
        s = self._session(session_uuid)
        if s is None:
            return
        mt = _NUDGE.match(text)
        with s.lock:
            s.tf_nudge = mt.group(1).lower() if mt else None

    def tf_clamp_plan(self, session_uuid: str, now_us: int, times_us: np.ndarray, xy: np.ndarray) -> np.ndarray | None:
        """v5d: within TF_CLAMP_S s after a hand-back on "model", plan poses up to +3 s may not sit further from the stored route
        than max(TF_CLAMP, the car's own offset); the excess is taken off along the route normal (poses after +3 s keep the +3 s
        pose's correction). None when nothing is changed."""
        s = self._session(session_uuid)
        if s is None or len(xy) < 2:
            return None
        with s.lock:
            if s.tf_on or int(now_us) > s.tf_clamp_until:
                return None
            route, car = s.route, s.latest_pose
        if route is None or car is None:
            return None
        sc, e, _ = self._project(route, car.xy, car.yaw_rad)
        limit = max(self.tf_clamp, abs(e))
        hd = _tangent_yaws(xy, car.yaw_rad)
        tau = (np.asarray(times_us, dtype=np.int64) - int(now_us)) / 1e6
        delta = np.zeros_like(xy)
        last = np.zeros(2)
        changed = False
        for i in range(len(xy)):
            if tau[i] <= 0.0:
                continue
            if tau[i] <= 3.0:
                st, d, nrm = self._project(route, xy[i], hd[i])
                last = np.zeros(2)
                if route.covers(st) and abs(d) > limit:
                    last = -math.copysign(abs(d) - limit, d) * nrm
                    changed = True
            delta[i] = last
        return xy + delta if changed else None

    def apply(self, session_uuid: str, response: Any, now_us: int, nav: str | None = None) -> Any:
        """Returns the response to send (a modified copy when the guard is on and fires). nav: see turn_follow (v5b)."""
        started = time.perf_counter()
        if self.tf and self.tf_tmax > 0.0:    # v5b TF_TMAX counts from the session's first drive call
            s0 = self._session(session_uuid)
            if s0 is not None and s0.tf_t0 is None:
                s0.tf_t0 = int(now_us)
        if self.tf and self.tf_coc:           # v5e: before any early return, so every fresh CoC is seen
            self.note_coc(session_uuid, _coc_text(response))
        poses = response.trajectory.poses
        if len(poses) < 2:
            return response
        times = np.array([int(p.timestamp_us) for p in poses], dtype=np.int64)
        xy = np.array([(p.pose.vec.x, p.pose.vec.y) for p in poses], dtype=np.float64)
        res = self.check(session_uuid, now_us, times, xy)
        if res is None:
            return response
        rec = {"event": "guard", "session_uuid": str(session_uuid), "t": int(now_us), "covered": res["covered"],
               "e": round(res["e"], 3), "p": round(res["p"], 3), "fire": res["fire"]}
        if "t_ahead" in res:
            rec["t_ahead"] = round(res["t_ahead"], 2)
        if "esc" in res:
            rec["esc"] = round(res["esc"], 2)
        out = response
        if res["fire"]:
            delta = self.shift(res["route"], now_us, times, xy, res.get("esc", 0.0), res.get("headings"))
            rec["max_shift"] = round(float(np.hypot(delta[:, 0], delta[:, 1]).max()), 3)
            k3 = min(int(np.searchsorted(times, now_us + int(self.t_check_s * 1e6))), len(xy) - 1)
            rec["shift_t3"] = round(float(np.hypot(*delta[k3])), 3)
            if self.mode == "on":
                out = type(response)()
                out.CopyFrom(response)
                new_xy = xy + delta
                heading_turn = _heading_turn(xy, new_xy)
                for pose, (x, y), turn in zip(out.trajectory.poses, new_xy, heading_turn):
                    pose.pose.vec.x = float(x)
                    pose.pose.vec.y = float(y)
                    if turn != 0.0:
                        _rotate_z(pose.pose.quat, turn)
        if self.tf:
            cur = np.array([(p.pose.vec.x, p.pose.vec.y) for p in out.trajectory.poses], dtype=np.float64)
            tf = self.turn_follow(session_uuid, now_us, times, cur, nav)
            if tf is not None:
                rec.update(tf["rec"])
                if tf["xy"] is not None and self.mode == "on":
                    if out is response:
                        out = type(response)()
                        out.CopyFrom(response)
                    heading_turn = _heading_turn(cur, tf["xy"])
                    for pose, (x, y), turn in zip(out.trajectory.poses, tf["xy"], heading_turn):
                        pose.pose.vec.x = float(x)
                        pose.pose.vec.y = float(y)
                        if turn != 0.0:
                            _rotate_z(pose.pose.quat, turn)
        if self.tf and self.tf_clamp > 0.0:
            cur = np.array([(p.pose.vec.x, p.pose.vec.y) for p in out.trajectory.poses], dtype=np.float64)
            cl = self.tf_clamp_plan(session_uuid, now_us, times, cur)
            if cl is not None:
                rec["tf_clamp"] = round(float(np.hypot(*(cl - cur).T).max()), 2)
                if self.mode == "on":
                    if out is response:
                        out = type(response)()
                        out.CopyFrom(response)
                    heading_turn = _heading_turn(cur, cl)
                    for pose, (x, y), turn in zip(out.trajectory.poses, cl, heading_turn):
                        pose.pose.vec.x = float(x)
                        pose.pose.vec.y = float(y)
                        if turn != 0.0:
                            _rotate_z(pose.pose.quat, turn)
        if self.tcap:
            cur = np.array([(p.pose.vec.x, p.pose.vec.y) for p in out.trajectory.poses], dtype=np.float64)
            cap = self.speed_cap(session_uuid, now_us, times, cur)
            if cap is not None:
                rec["tcap"] = round(cap["v1"] - cap["v1_cap"], 2)
                rec["tcap_back"] = round(cap["back_max"], 2)
                if self.mode == "on":
                    if out is response:
                        out = type(response)()
                        out.CopyFrom(response)
                    heading_turn = _heading_turn(cur, cap["xy"])
                    for pose, (x, y), turn in zip(out.trajectory.poses, cap["xy"], heading_turn):
                        pose.pose.vec.x = float(x)
                        pose.pose.vec.y = float(y)
                        if turn != 0.0:
                            _rotate_z(pose.pose.quat, turn)
        rec["us"] = int((time.perf_counter() - started) * 1e6)
        self._log(rec)
        return out


def _cap_profile(route: Polyline, sc: float, alat: float, kmin: float, adec: float, vmin: float):
    """v4 TCAP: (stations, speed caps) at 1 m along the stored route from the car's station; None if < 12 m of route ahead"""
    end = min(route.length - MARGIN_M, sc + 80.0)
    if end - sc < 12.0:
        return None
    ss = np.arange(sc, end, 1.0)
    pts = np.column_stack([np.interp(ss, route.cum, route.p[:, 0]), np.interp(ss, route.cum, route.p[:, 1])])
    h = np.unwrap(np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0])))
    h = np.append(h, h[-1])
    w = 5
    kap = np.zeros_like(h)
    kap[w:-w] = (h[2 * w:] - h[:-2 * w]) / (2.0 * w)
    kap[:w] = kap[w]
    kap[-w:] = kap[-w - 1]
    v = np.where(np.abs(kap) >= kmin, np.sqrt(alat / np.maximum(np.abs(kap), 1e-4)), 40.0)
    v = np.clip(v, vmin, 40.0)
    for k in range(len(v) - 2, -1, -1):
        v[k] = min(v[k], math.sqrt(v[k + 1] ** 2 + 2.0 * adec))
    return ss, v


def _coc_text(response: Any) -> str | None:
    """v5e: the reasoning text a fresh inference put in the drive response's debug info; None on cached calls or any error"""
    try:
        raw = bytes(response.debug_info.unstructured_debug_info)
        if b"reasoning_text" not in raw:
            return None
        d = pickle.loads(raw)
        t = d.get("reasoning_text") if isinstance(d, dict) else None
        return t if isinstance(t, str) else None
    except Exception:  # noqa: BLE001  a debug field must never stop the guard
        return None


def _interp_xy(cum: np.ndarray, pts: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _tf_measure(route: Polyline, sc: float, xy: np.ndarray) -> dict[str, float] | None:
    """v5: the stored route's sustained turn ahead of the car against the plan over the same stations (5 m chords at 1 m steps,
    unwrapped): s1 = where the route has first turned 15 deg, dh_r / dh_p = route / plan heading 15-25 m past s1 minus at the
    car (medians), post = that route heading; None without such a turn or when the plan or the route ends before s1 + 30 m"""
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = min(float(cum[-1]), route.length - MARGIN_M - sc)
    if L < 30.0:
        return None
    ss = np.arange(0.0, L - 5.0 + 1e-9, 1.0)
    ra, rb = _interp_xy(route.cum, route.p, sc + ss), _interp_xy(route.cum, route.p, sc + ss + 5.0)
    hr = np.unwrap(np.arctan2(rb[:, 1] - ra[:, 1], rb[:, 0] - ra[:, 0]))
    big = np.flatnonzero(np.abs(hr - hr[0]) >= math.radians(15.0))
    if not len(big) or ss[big[0]] + 25.0 > L - 5.0 + 1e-6:
        return None
    s1 = float(ss[big[0]])
    pa, pb = _interp_xy(cum, xy, ss), _interp_xy(cum, xy, ss + 5.0)
    hp = np.unwrap(np.arctan2(pb[:, 1] - pa[:, 1], pb[:, 0] - pa[:, 0]))
    near, far = ss <= 5.0, (ss >= s1 + 15.0) & (ss <= s1 + 25.0)
    pre, post = float(np.median(hr[near])), float(np.median(hr[far]))
    return {"s1": s1, "dh_r": post - pre, "dh_p": float(np.median(hp[far]) - np.median(hp[near])), "post": post}


def _tf_turn_ahead(route: Polyline, sc: float, span: float) -> tuple[float, float] | None:
    """v5b: (heading change of the stored route over the next `span` m, its heading at the car) from 5 m chords; None when less
    than 10 m of route is left"""
    L = min(span, route.length - MARGIN_M - sc)
    if L < 10.0:
        return None
    ss = np.arange(0.0, L - 5.0 + 1e-9, 1.0)
    ra, rb = _interp_xy(route.cum, route.p, sc + ss), _interp_xy(route.cum, route.p, sc + ss + 5.0)
    hr = np.unwrap(np.arctan2(rb[:, 1] - ra[:, 1], rb[:, 0] - ra[:, 0]))
    return float(hr[-1] - hr[0]), float(hr[0])


def _tf_path(route: Polyline, sc: float, e: float, start: np.ndarray, merge: float, length: float) -> np.ndarray:
    """v5: the path to follow, at 0.5 m steps from `start` (the plan's first pose): the stored route from the car's station,
    smoothed over +-3 m, plus the car's offset e along the route normal and start's remaining difference, both merged out over
    `merge` m (smoothstep); straight on past the route's end"""
    end = min(route.length - MARGIN_M, sc + length)
    us = np.arange(0.0, max(end - sc, 0.5) + 1e-9, 0.5)
    raw = _interp_xy(route.cum, route.p, sc + us)
    k = 6
    pad = np.vstack([np.repeat(raw[:1], k, axis=0), raw, np.repeat(raw[-1:], k, axis=0)])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    sm = np.column_stack([np.convolve(pad[:, 0], ker, mode="valid"), np.convolve(pad[:, 1], ker, mode="valid")])
    d = np.gradient(sm, axis=0) if len(sm) > 1 else np.array([[math.cos(0.0), math.sin(0.0)]])
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    x = np.clip(us / max(merge, 1e-6), 0.0, 1.0)
    keep = 1.0 - (3.0 * x * x - 2.0 * x ** 3)
    d0 = np.asarray(start, dtype=np.float64) - (sm[0] + e * nrm[0])
    path = sm + keep[:, None] * (e * nrm + d0)
    extra = length - (end - sc)
    if extra > 0.0 and len(path) > 1:
        t = path[-1] - path[-2]
        t = t / max(float(np.hypot(*t)), 1e-9)
        path = np.vstack([path, path[-1] + t * np.arange(0.5, extra + 0.5, 0.5)[:, None]])
    return path


def _tf_cap(path: np.ndarray, alat: float, vmin: float) -> tuple[np.ndarray, np.ndarray]:
    """v5: arc length along `path` and the bend speed cap sqrt(alat * radius) there (heading change over a 6 m window, the
    tightest within the next 5 m so the arc speed is reached at its entry, radius <= 50 m only, cap >= vmin)"""
    seg = np.hypot(*np.diff(path, axis=0).T)
    S = np.concatenate([[0.0], np.cumsum(seg)])
    h = np.unwrap(np.arctan2(np.gradient(path[:, 1]), np.gradient(path[:, 0])))
    kap = np.zeros(len(path))
    for i in range(len(path)):
        a, b = int(np.searchsorted(S, S[i] - 3.0)), min(int(np.searchsorted(S, S[i] + 3.0)), len(path) - 1)
        if S[b] - S[a] > 1.0:
            kap[i] = (h[b] - h[a]) / (S[b] - S[a])
    ka = np.abs(kap)
    ka = np.array([ka[i:max(int(np.searchsorted(S, S[i] + 5.0)), i + 1)].max() for i in range(len(ka))])
    vcap = np.where(ka >= 0.02, np.sqrt(alat / np.maximum(ka, 1e-4)), 99.0)
    return S, np.maximum(vcap, vmin)


def _tf_need_decel(path: np.ndarray, v0: float, alat: float, vmin: float) -> float:
    """v5c: the braking (m/s^2) a car at v0 needs to be under the bend cap everywhere along `path`"""
    S, vcap = _tf_cap(path, alat, vmin)
    m = S > 1.0
    return float(max(((v0 ** 2 - vcap[m] ** 2) / (2.0 * S[m])).max(), 0.0)) if m.any() else 0.0


def _tf_retime(path: np.ndarray, tau: np.ndarray, v: np.ndarray, alat: float, adec: float, abrake: float,
               vmin: float, aacc: float = 2.0) -> tuple[np.ndarray, float]:
    """v5: positions along `path` at the plan's times: the plan's own segment speeds `v` under the bend cap (_tf_cap), braking for
    the cap <= adec before bends and never harder than abrake, speeding up again <= aacc; never faster than the plan at the same
    time, so the plan's own braking always stays; returns (positions, new speed at +1 s)"""
    S, vcap = _tf_cap(path, alat, vmin)
    for i in range(len(vcap) - 2, -1, -1):
        vcap[i] = min(vcap[i], math.sqrt(vcap[i + 1] ** 2 + 2.0 * adec * (S[i + 1] - S[i])))
    dt = np.diff(tau)
    Sn = np.zeros(len(tau))
    vn = np.zeros(len(dt))
    vprev = float(v[0])
    for i in range(len(dt)):
        vc = float(np.interp(Sn[i], S, vcap))
        vi = min(float(v[i]), max(vc, vprev - abrake * float(dt[i])), vprev + aacc * float(dt[i]))
        vi = max(vi, 0.0)
        vn[i] = vi
        Sn[i + 1] = min(Sn[i] + vi * float(dt[i]), float(S[-1]))
        vprev = vi
    new = np.column_stack([np.interp(Sn, S, path[:, 0]), np.interp(Sn, S, path[:, 1])])
    k1 = min(int(np.searchsorted(tau, 1.0)), len(vn) - 1)
    return new, float(vn[k1])


def _plan_gap(route: Polyline, sc: float, e: float, xy: np.ndarray, merge: float, span: float = 25.0) -> float:
    """v5g: largest distance of the plan's points within its first `span` m from the path the turn-follow follows from here"""
    path = _tf_path(route, sc, e, xy[0], merge, span + 10.0)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    pts = xy[cum <= span]
    return max(float(np.min(np.hypot(*(path - q).T))) for q in pts) if len(pts) else 0.0


def _blind_route(route: Polyline, car: Pose2D, radius: float, gap_max: float, back: float, gap_min: float = 2.0) -> Polyline | None:
    """v5f: the virtual route while the car is before the stored route's start: `back` m straight behind the car, a connector
    from the car pose to the route's first point arriving with the route's first direction (over its first 5 m), the stored
    route. None unless the car lies more than 0.5 m behind the first point along that direction and 2 .. gap_max m from it."""
    p0 = route.p[0]
    k5 = int(min(np.searchsorted(route.cum, 5.0), len(route.p) - 1))
    u0 = route.p[k5] - p0
    n0 = float(np.hypot(*u0))
    if n0 < 1e-6:
        return None
    along = float((car.xy - p0) @ (u0 / n0))
    gap = float(np.hypot(*(car.xy - p0)))
    if along > -0.5 or gap < gap_min or gap > gap_max:
        return None
    lead, _ = _connector(car.x, car.y, car.yaw_rad, p0, math.atan2(u0[1], u0[0]), radius, 10.0)
    tail = car.xy - back * np.array([math.cos(car.yaw_rad), math.sin(car.yaw_rad)])
    pts = _dedupe(np.vstack([tail[None, :], lead, route.p]))
    return Polyline(pts) if len(pts) >= 2 else None


def _connector(x: float, y: float, yaw: float, end: np.ndarray, end_heading: float, radius: float,
               min_turn_deg: float) -> tuple[np.ndarray, bool]:
    """v5f: (points about 1 m apart without the end point, whether it is the straight-arc-straight shape) from the pose
    (x, y, yaw) to `end` arriving with `end_heading`; a copy of nav/tracker_fsm6.connector (the driver image has no nav package)"""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = end[0] - x, end[1] - y
    x0, y0 = dx * c + dy * s, -dx * s + dy * c  # the end in the ego's frame
    theta = math.atan2(math.sin(end_heading - yaw), math.cos(end_heading - yaw))
    local = None
    if abs(theta) >= math.radians(min_turn_deg):
        sign = 1.0 if theta > 0 else -1.0
        th = abs(theta)
        b = (sign * y0 - radius * (1.0 - math.cos(th))) / math.sin(th)
        a = x0 - radius * math.sin(th) - b * math.cos(th)
        if a >= 0.0 and b >= 0.0:
            pts = [np.array([t, 0.0]) for t in np.arange(0.0, a, 1.0)]
            n = max(2, int(radius * th))
            for k in range(n):
                phi = th * k / n
                pts.append(np.array([a + radius * math.sin(phi), sign * radius * (1.0 - math.cos(phi))]))
            corner = np.array([a + radius * math.sin(th), sign * radius * (1.0 - math.cos(th))])
            direction = np.array([math.cos(th), sign * math.sin(th)])
            pts += [corner + direction * t for t in np.arange(0.0, b, 1.0)]
            local = np.array(pts)
    arc = local is not None
    if local is None:  # cubic Hermite from (0, 0) heading +x to (x0, y0) heading theta
        chord = math.hypot(x0, y0)
        m0, m1 = np.array([chord, 0.0]), chord * np.array([math.cos(theta), math.sin(theta)])
        u = np.linspace(0.0, 1.0, max(3, int(chord * 2)))[:-1, None]
        h10, h01, h11 = u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        local = h10 * m0 + h01 * np.array([x0, y0]) + h11 * m1
    return np.stack([x + local[:, 0] * c - local[:, 1] * s, y + local[:, 0] * s + local[:, 1] * c], axis=1), arc


def _tangent_yaws(xy: np.ndarray, fallback: float) -> np.ndarray:
    """v4: heading of each plan pose from its neighbours (central difference); the car's yaw where the plan moves < 5 cm"""
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 2:
        return np.full(len(xy), fallback)
    d = np.gradient(xy, axis=0)
    out = np.arctan2(d[:, 1], d[:, 0])
    still = np.hypot(d[:, 0], d[:, 1]) < 0.05
    out[still] = fallback
    return out


def _heading_turn(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Per pose: tangent heading of the new path minus that of the old (central differences; 0 where a step < 5 cm)."""
    n = len(old)
    turn = np.zeros(n)
    for i in range(n):
        a, b = max(i - 1, 0), min(i + 1, n - 1)
        do, dn = old[b] - old[a], new[b] - new[a]
        if np.hypot(*do) < 0.05 or np.hypot(*dn) < 0.05:
            continue
        diff = math.atan2(dn[1], dn[0]) - math.atan2(do[1], do[0])
        turn[i] = math.atan2(math.sin(diff), math.cos(diff))
    return turn


def _rotate_z(quat: Any, angle: float) -> None:
    """quat <- q_z(angle) * quat (proto with w, x, y, z)."""
    cw, sz = math.cos(angle / 2.0), math.sin(angle / 2.0)
    w, x, y, z = quat.w, quat.x, quat.y, quat.z
    quat.w = cw * w - sz * z
    quat.x = cw * x - sz * y
    quat.y = cw * y + sz * x
    quat.z = cw * z + sz * w

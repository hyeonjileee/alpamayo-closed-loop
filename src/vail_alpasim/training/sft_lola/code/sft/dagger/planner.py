#!/usr/bin/env python3
"""DAgger recovery planner: the "teacher" that labels off-path states (DAGGER.md 6.0, D79).

Given the ego state at a tick of a closed-loop rollout, it returns a 6.4 s trajectory that brings the car
back onto the recorded human path (GT). It sees what the model cannot: the GT path and timing, the logged
actors and the map. It is kept deliberately plain so that similar scenes get similar labels:

  1. Default candidate: lateral 5th-order merge onto the GT path in T = 2.5 s (Frenet frame of the GT path),
     speed = the human's speed at the ego's own position on the path (capped by sqrt(3/|kappa|) in curves),
     IDM gap to the logged car ahead, stop where the stop rules say (Teacher._classify_stops: wait line,
     STOP sign, recording that ends stopped; a queue only while the human still stands in it, v3o). A stop the
     car has already passed by 0.5-5 m while the human still stands there: brake to a standstill (v3o); farther
     past: the label is flagged `past_stop` (labelling drops it). Pulling away from a place where the human
     stood: at least the human's own acceleration at the same speed (v3o). Approaching a stop that is still active:
     the human's own approach speed (v3p). Faster than the human was at this place: brake (<= 3 m/s^2) to be at its
     speed at the places just ahead (v3p). The curve speed limit is never below the human's own speed there (v3p).
     Road users coming toward the car are not lead cars, and the lead-car rule is the ACC model (IDM blended with the
     constant-acceleration heuristic), easing into a short gap instead of braking hard (v3p).
  2. If the default fails a check, try the alternatives in a fixed order and take the first that passes:
     T = 3.0, 3.5, 4.0, 2.0 s; (before v3o: away from the road edge by 0.5-2 m after an offroad / edge failure);
     hold the current offset 1 s then merge; target speed -1, -2 m/s; yield behind the actor that the
     earlier candidates hit (decel cap 1.5, 2.5, 4 m/s^2); wait 2 / 3 / 4.5 s; stop. Wait and stop need a
     visible reason (v3o): an active stop point within reach, or a road user an earlier candidate hit or came too
     close to that is not wholly behind the car. At >= 54 km/h a passing merge that needs more combined acceleration
     than max(3, the human's own lateral + 0.5) m/s^2 gives way to a longer merge (T3 .. T4) that stays under it (v3p).
  3. If nothing passes, report failure (labelling drops the state; the oracle drives the least-bad one).
  4. Never move for a reason the cameras cannot show: no catch-up of the time lag behind the human, no stop
     at a place the human already left.

Checks (all with the official eval geometry, eval/scorers + eval/data RAABB with the run's shrink/rounding),
over the whole 6.4 s label while it stays inside the recording in time and path length (at least 3.5 s):
  collision  ego box vs every logged actor box, any contact (front, side or rear)
  offroad    the official offroad rule (no lane covers the box and a same-level road edge is touched),
             plus a margin: not covered and closer than 0.3 m to the edge and closer than the GT is there
             (a car that starts inside the margin: its own distance - 0.05 m for the first 1 s, v3o)
  corridor   lateral distance of the box centre to the GT box-centre polyline (official rule) <= 3.8 m
  kinematics |v^2 kappa| <= max(4, human's + 1) m/s^2, combined accel <= that + 1, |kappa| <= max(0.19,
             path's + 0.03) 1/m, accel in [min(-4, a0), max(1.5, a0)] m/s^2
  controller the official MPC drives the candidate 3.5 s from the full vehicle state; the driven path gets
             the same checks, and driven lateral / combined accel must stay within limit + 0.5 / + 1.5

Coordinates: the ASL local frame; poses are rig poses unless named *_aabb.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import shapely
from scipy.interpolate import make_smoothing_spline

from alpasim_utils.geometry import Pose, Trajectory
from eval.data import RenderableTrajectory, SimulationResult
from eval.scorers.ground_truth import _end_direction, _lateral_distance_to_gt
from eval.scorers.offroad import _closest_road_edge_distance_2d, _get_lane_polygon

DT = 0.1
TICK_US = 100_000
NK = 64          # label points t0 + 0.1 .. 6.4 s
NCHK = 35        # checks on t0 + 0.1 .. 3.5 s (the part the controller tracks under N=16)


@dataclasses.dataclass
class Params:
    T_default: float = 2.5
    T_alts: tuple = (3.0, 3.5, 4.0, 2.0)
    T_fast: tuple = ()
    hold_s: float = 1.0
    speed_drops: tuple = (1.0, 2.0)
    L_min: float = 10.0          # minimum merge length (low speed) of the T_default merge; the T alternatives get
                                 # L_min * T / T_default, else at low speed all of them were the same 10 m merge
                                 # and a slow left turn had no gentler candidate (d1a25a99, 00169207, 10-08 v3l)
    tau_v: float = 1.5           # speed relaxation toward the human's speed at that place [s] (v3o: 2.5 closed a
                                 # 3.2 m/s deficit only to 2.4 at 1.6 s; the human's own changes are fed forward)
    a_min: float = -2.0          # ... with at most this deceleration (stops, lead cars, yields have their own)
    a_max: float = 1.5
    a_stop: float = -4.0
    jerk: float = 0.2            # max change of acceleration per 0.1 s while tracking speed (2 m/s^3) ...
    jerk_react: float = 0.4      # ... reacting to a lead car, a yield or a stop point (4 m/s^3) ...
    jerk_emerg: float = 1.0      # ... and when that needs more than a_hard of braking (10 m/s^3)
    a_hard: float = -2.0
    b_stop: float = 2.5          # comfortable deceleration toward a stop point
    tau_stop: float = 1.0        # relaxation onto the comfortable stopping curve [s]
    lat_comf: float | None = None  # merge comfort (stretch the merge until it adds <= this lateral acc): OFF.
    T_comf_max: float = 6.0        # Tested 10-08 (oracle v3c/v3d): a model that learns only part of the label
                                   # leaves the road more often (appendix B test 1 found the same, D79)
    kappa_init_max: float = 0.05 # clip of the car's current curvature carried into the merge [1/m]
    lat_acc_max: float = 4.0      # lateral acceleration limit [m/s^2] ...
    lat_acc_margin: float = 1.0   # ... or, where the human turned harder, the human's own + this margin
    kappa_max: float = 0.19       # label curvature limit [1/m]: the action check |normalized action| <= 7.5 is
                                  # |kappa| <= 0.196 (curvature std 0.0261 in the artifact's action space)
    yield_decels: tuple = (1.5, 2.5, 4.0)   # yield to the actor a candidate hit: max deceleration [m/s^2]
    away_offsets: tuple = ()     # v3o: OFF. Was (0.5, 1, 1.5, 2) m for a mapped edge crossing the human path; map errors
                                 # are now excluded (labels.map_trap, D91), and the 8 away labels left held their offset
                                 # to 6.4 s, 3 of them on the far side of the human path (readiness audit L1)
    # (before v3o) away_offsets = (0.5, 1.0, 1.5, 2.0): where following the human path touches a road edge (the map's edge can
                                            # cross the human path at corners): keep this far off it, away from the edge
    yield_lat: float = 3.5        # that actor counts while within one lane (+ half widths) of the path
    corridor_max: float = 3.8
    edge_margin: float = 0.3
    edge_horizon: int = 64        # offroad / edge-margin checks over the whole label (collision, corridor: 3.5 s)
    gt_edge_slack: float = 0.1
    idm_s0: float = 2.0          # lead-vehicle gap: minimum bumper gap [m]
    idm_T: float = 1.2           # lead-vehicle gap: time headway [s] (the human's own gap wins when smaller)
    lat_curve: float = 3.0       # curve speed limit: v <= sqrt(lat_curve / |kappa|) [m/s^2] (appendix B)
    b_curve: float = 2.0         # braking toward that limit before a curve [m/s^2]
    v_stop: float = 0.3          # GT speed below this counts as stopped
    stop_min_s: float = 0.5      # a GT stop must last at least this long
    proj_max_heading: float = math.radians(60)
    # v3n (10-09, figure review round 2): labels passed pedestrians at 0.21 m and a car at 3 cm (contact only was
    # checked), braked late into a slowing queue and pulled out of a turn far slower than the human
    clear_vehicle: float = 0.3   # box-to-box gap kept to cars ahead / beside (official boxes); never more than the
    clear_vru: float = 0.5       # human's own smallest gap to that road user - 0.05; pedestrians / cyclists: clear_vru.
                                 # Road users behind the car: contact only (they replay and do not react)
    ff_speed: bool = True        # feed the human's speed change along the path forward: brake / speed up where it did
    a_rel_margin: float = 0.3    # ... up to the human's own acceleration / braking at that place + this
    wait_s: tuple = (2.0, 3.0, 4.5)  # stop, then go again this long after t0 (tried before the plain 'stop')
    # v3o (10-09, readiness audit): a stop passed by a little, pull-away from standstill, braking with no visible
    # cause, a car that starts near a curb
    stop_past_max: float = 5.0   # an active line / STOP-sign / end stop (the human stands there at t0) that the car
                                 # is already past by 0.5 m to this: brake to a standstill now (the label drove on
                                 # through a red light, a35a2bdf); farther past: flagged past_stop, no label
    dep_follow: bool = True      # pulling away from where the human stood: at least the human's acceleration at the
                                 # same speed in its own pull-away (the bridged target gave 0.4 m/s^2, ~1 s late)
    edge_start_s: float = 1.0    # a car that starts within the edge margin: for this long the margin is its own
    edge_start_tol: float = 0.05 # current edge distance - this (touching is never allowed), then the full margin
    # v3p (10-09, G0 picture review of 40 random v3o labels: 1 wrong, 10 questionable); each change has a switch (ablations)
    curve_follow_human: bool = False  # OFF (tested 10-09 13:18): curve speed limit not below the human's own speed there,
    curve_follow_max: float = 4.0     # up to this lateral acc. It answered g0_A_03 (an on-path label 4-6 km/h below the human
                                      # in a curve) but made half-learned labels fail in the oracle (5361354b collision at
                                      # alpha 0.5 / 0.8, 45d935e4 offroad at 0.8; without the 4.0 ceiling also 3764254a,
                                      # where the human turned at 7.9 m/s^2) - the same lesson as the comfort-merge test (D84)
    stop_approach_human: bool = True  # approach an active stop at the human's own (unbridged) approach speed
    look_ahead: bool = True           # brake for a real slowdown ahead when faster than the human here
    acc_model: bool = True            # lead-car rule = ACC model (IDM + constant-acceleration heuristic)
    oncoming_not_lead: bool = True    # road users coming toward us are not lead cars
    comfort_gate: bool = True         # at speed, prefer a longer merge over a harsh one
    comfort_v: float = 15.0      # at >= 54 km/h a merge (default, T3, T3.5) that needs more combined acceleration than
    comfort_comb: float = 3.0    # max(this, the human's own lateral acc there + 0.5) is kept only if no longer merge
                                 # (T3 .. T4) passes under it (g0_D_26: 89 km/h, 2.7 m back in 1.7 s while braking -4)
    acc_cool: float = 0.99       # lead-car rule = the ACC model (Kesting, Treiber, Helbing 2010): IDM blended with the
                                 # constant-acceleration heuristic, so a gap shorter than wished but closing slowly is
                                 # eased into instead of braked for (g0_D_26: -4 / -3 m/s^2 behind a truck 20 m ahead
                                 # while 2.5 m/s faster; the human kept 31 m at 83 km/h)
    look_ahead_m: float = 40.0   # faster than the human's speed at places just ahead (a curve, a slowdown): brake so as
    b_look: float = 2.5          # to be at its speed when there, at most this hard (g0_F_35: 9 km/h over the human into a
                                 # tight curve, planned 5.0 m/s^2 lateral). Only for a real slowdown >= 10 m ahead (the
                                 # human's speed there >= 1 m/s below its speed here); the excess speed right here is the
                                 # 1.5 s relaxation's job (with the nearest points the label braked -3 at speed for any
                                 # small excess: 20 of 73 fast test labels)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def quat_yaw(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], dtype=np.float32)


def quintic_coeffs(d0, d1, d2, L):
    """d(x), x in [0, L]: d(0)=d0, d'(0)=d1, d''(0)=d2, d(L)=d'(L)=d''(L)=0."""
    a0, a1, a2 = d0, d1, d2 / 2.0
    A = np.array([[L**3, L**4, L**5], [3 * L**2, 4 * L**3, 5 * L**4], [6 * L, 12 * L**2, 20 * L**3]])
    b = np.array([-(a0 + a1 * L + a2 * L**2), -(a1 + 2 * a2 * L), -2 * a2])
    a3, a4, a5 = np.linalg.solve(A, b)
    return np.array([a0, a1, a2, a3, a4, a5])


def poly_eval(c, x, L):
    """value, 1st, 2nd derivative of the quintic, held at 0 beyond L."""
    xx = np.clip(x, 0.0, L)
    v = sum(c[i] * xx**i for i in range(6))
    d = sum(i * c[i] * xx ** (i - 1) for i in range(1, 6))
    dd = sum(i * (i - 1) * c[i] * xx ** (i - 2) for i in range(2, 6))
    beyond = x >= L
    return np.where(beyond, 0.0, v), np.where(beyond, 0.0, d), np.where(beyond, 0.0, dd)


class GTPath:
    """The recorded human path as a function of arc length, with its timing."""

    def __init__(self, gt: Trajectory, p: Params, ext_m: float = 200.0, ds: float = 0.25):
        t = np.asarray(gt.timestamps_us, dtype=np.int64)
        xyz = np.asarray(gt.positions, dtype=np.float64)
        yaw_rec = np.unwrap(np.asarray(gt.yaws, dtype=np.float64))
        raw = np.hypot(*np.diff(xyz[:, :2], axis=0).T)
        dts = np.diff(t) / 1e6
        # standstill jitter of the recorded pose must not count as travel (it zig-zags the path
        # and makes huge curvature near stops): a step counts only when the human was moving
        step = np.r_[0.0, np.where(raw / np.maximum(dts, 1e-6) >= p.v_stop, raw, 0.0)]
        s_t = np.cumsum(step)                          # arc length at each GT sample
        self.t_us, self.s_t = t, s_t
        v_t = np.gradient(s_t, t / 1e6)
        self.v_t = v_t
        keep = np.r_[True, step[1:] > 0]               # geometry from moving samples only
        xyz = xyz[keep]
        yaw_rec = yaw_rec[keep]
        s_geo = s_t[keep]
        # stationary intervals (human stopped) -> stop points
        stopped = v_t < p.v_stop
        self.stops = []                                 # (t_start_us, t_end_us, s_stop)
        i = 0
        while i < len(t):
            if stopped[i]:
                j = i
                while j + 1 < len(t) and stopped[j + 1]:
                    j += 1
                if (t[j] - t[i]) / 1e6 >= p.stop_min_s or j == len(t) - 1:
                    self.stops.append((int(t[i]), int(t[j]) if j < len(t) - 1 else np.iinfo(np.int64).max, float(s_t[i])))
                i = j + 1
            else:
                i += 1
        self.end_stopped = bool(stopped[-1])
        # the human's pull-away after each stop (v3o): acceleration as a function of its speed, from the end of
        # the stop until it stops speeding up (at most 10 s); and the speed and place it reached
        vs5 = np.convolve(np.pad(v_t, 2, mode="edge"), np.ones(5) / 5, "valid")
        a_t = np.gradient(vs5, t / 1e6)
        self.pullaway = []
        for (ta, tb, ss) in self.stops:
            if tb == np.iinfo(np.int64).max:
                self.pullaway.append(None)
                continue
            i0 = int(np.clip(np.searchsorted(t, tb), 0, len(t) - 1))
            i1 = i0
            while i1 + 1 < len(t) and t[i1 + 1] - tb <= 10_000_000 and (a_t[i1 + 1] > 0.1 or i1 - i0 < 3):
                i1 += 1
            V = np.maximum.accumulate(vs5[i0:i1 + 1])
            A = np.clip(a_t[i0:i1 + 1], 0.0, None)
            keep = np.r_[True, np.diff(V) > 1e-3]
            self.pullaway.append((V[keep], A[keep], float(V[-1]), float(s_t[i1])) if i1 > i0 else None)
        L_gt = float(s_t[-1])
        # resample by arc length (moving part defines geometry)
        s = np.arange(0.0, L_gt + 1e-9, ds)
        if len(s) < 2:
            s = np.array([0.0, max(L_gt, 0.01)])
        z = np.interp(s, s_geo, xyz[:, 2])
        # Geometry (the Frenet frame, psi0, label positions): a cubic smoothing spline (lam 0.5) through the
        # recorded positions and ITS tangent, so positions and headings agree. It moves the points < 1 cm (p95, 11
        # scenes, 10-08) and damps the few-cm jumps the recording sometimes has. (Mixing spline positions with the
        # recorded heading, 0.2-1 deg off the path, started every label 0.35 deg off the car's heading: a 0.2 m
        # in-image round-trip error at 1.6 s, 4411c098.)
        # Curvature (curve speed limit, lateral-acceleration checks, the 1 - kappa d factor): from the RECORDED
        # heading, linear in s plus a 1.25 m box. The tangent of the 10 Hz polyline turns in steps at every
        # sample (a curvature comb that read 1.5x the human's real lateral acceleration in a fast curve,
        # 5361354b), and even the spline's tangent turned a 3 cm position jump at 122 km/h into 8.4 m/s^2
        # (ab09743b; recorded heading: 0.2) and 13.7 instead of 3.3 (45d935e4).
        if len(s_geo) >= 6:
            spx = make_smoothing_spline(s_geo, xyz[:, 0], lam=0.5)
            spy = make_smoothing_spline(s_geo, xyz[:, 1], lam=0.5)
            x, y = spx(s), spy(s)
            yaw = np.unwrap(np.arctan2(spy.derivative()(s), spx.derivative()(s)))
        else:
            x, y = np.interp(s, s_geo, xyz[:, 0]), np.interp(s, s_geo, xyz[:, 1])
            yaw = None
        yaw_r = np.interp(s, s_geo, yaw_rec) if len(s_geo) >= 2 else np.full(len(s), yaw_rec[0])
        k = 5
        yaw_r = np.convolve(np.pad(yaw_r, k // 2, mode="edge"), np.ones(k) / k, "valid")
        if yaw is None:
            yaw = yaw_r
        else:
            yaw = yaw_r[0] + np.unwrap(yaw - yaw_r[0])
        # extension past a moving end: constant-curvature arc, curvature averaged over the last 10 m and capped
        # (a recording that ends creeping off a stop has heading noise; fitted on 5 m it made a 200 m circle that
        # came back next to the road, 16fc3dfe)
        if not self.end_stopped and ext_m > 0:
            n10 = min(len(s) - 1, max(2, int(10.0 / ds)))
            kap = float((yaw_r[-1] - yaw_r[-1 - n10]) / max(s[-1] - s[-1 - n10], 1e-6)) if n10 >= 1 else 0.0
            kap = float(np.clip(kap, -0.02, 0.02))
            se = np.arange(ds, ext_m + 1e-9, ds)
            ye = yaw[-1] + kap * se
            xe = x[-1] + np.cumsum(np.cos(ye) * ds)
            yy = y[-1] + np.cumsum(np.sin(ye) * ds)
            s = np.r_[s, s[-1] + se]
            yaw_r = np.r_[yaw_r, yaw_r[-1] + kap * se]
            x, y, z, yaw = np.r_[x, xe], np.r_[y, yy], np.r_[z, np.full(len(se), z[-1])], np.r_[yaw, ye]
        self.s, self.x, self.y, self.z, self.yaw = s, x, y, z, yaw
        self.kappa = np.gradient(yaw_r, s)
        self.L_rec = L_gt
        # human speed as a function of arc position, from the moving samples only
        mv = ~stopped
        if mv.sum() >= 2:
            order = np.argsort(s_t[mv])
            self._sv, self._vv = s_t[mv][order], v_t[mv][order]
        else:
            self._sv, self._vv = np.array([0.0, 1.0]), np.array([0.0, 0.0])
        vh = np.interp(s, self._sv, self._vv)
        n3 = max(1, int(round(3.0 / ds)))
        vh = np.convolve(np.pad(vh, (n3 // 2, n3 - 1 - n3 // 2), mode="edge"), np.ones(n3) / n3, "valid")
        # curve speed limit (DAGGER.md appendix B: v <= sqrt(3 / |kappa|)), reached by braking at most
        # p.b_curve before the curve: backward pass over the grid. v3p: never below the human's own speed at that
        # place: where the human took a curve faster, the limit made even an on-path label speed up, then brake 3x
        # harder than the human and drop 4-6 km/h below it (G0 review g0_A_03). It still caps the bridged stop dips.
        kab = np.maximum(np.abs(self.kappa), 1e-6)
        v_cap = np.sqrt(p.lat_curve / kab)
        vh_c = np.minimum(vh, np.sqrt(p.curve_follow_max / kab)) if p.curve_follow_human else np.zeros_like(vh)
        v_cap = np.maximum(v_cap, vh_c)
        v_allow = v_cap.copy()
        dsg = np.diff(s, prepend=s[0])
        for i in range(len(s) - 2, -1, -1):
            v_allow[i] = min(v_cap[i], math.sqrt(v_allow[i + 1] ** 2 + 2 * p.b_curve * dsg[i + 1]))
        self._v_curve = np.maximum(v_allow, vh_c)
        # the speed the label aims at along the path (v3n): the human's speed at each place, smoothed over 3 m,
        # with the dip of every stop bridged from the speed before the human's braking to the speed after its
        # pull-away. An active stop (the human still stands there, a STOP sign, a stopped end) is done by the stop
        # rule, a queue by the lead-car gap; once the human has left, a car arriving later need not slow for it.
        self._vh = vh                                    # the human's speed at each place (smoothed, not bridged)
        self._dvh = np.gradient(vh, s)
        self._a_h = vh * self._dvh                       # the human's acceleration at each place (raw, not bridged)
        vp = vh.copy()
        for (_, _, ss) in self.stops:
            i0 = int(np.clip(np.searchsorted(s, ss), 0, len(s) - 1))
            j = i0
            while j > 0 and s[i0] - s[j - 1] < 80.0 and vh[j - 1] >= vh[j] - 1e-3:
                j -= 1                                    # back to where the human started braking
            k2 = i0
            while k2 < len(s) - 1 and s[k2 + 1] - s[i0] < 120.0 and vh[k2 + 1] >= vh[k2] - 1e-3:
                k2 += 1                                   # on to where its pull-away ended
            if k2 > j:
                vp[j:k2 + 1] = np.maximum(vp[j:k2 + 1], np.interp(s[j:k2 + 1], [s[j], s[k2]], [vh[j], vh[k2]]))
        self._v_plan = np.minimum(vp, self._v_curve)
        self._dvds = np.gradient(self._v_plan, s)

    def at(self, s):
        s = np.asarray(s, dtype=float)
        return (np.interp(s, self.s, self.x), np.interp(s, self.s, self.y), np.interp(s, self.s, self.z),
                np.interp(s, self.s, self.yaw), np.interp(s, self.s, self.kappa))

    def v_human(self, s):
        return np.interp(s, self._sv, self._vv)

    def v_human_smooth(self, s):
        """The human's speed where it passed s, smoothed over 3 m, stop dips NOT bridged."""
        return np.interp(s, self.s, self._vh)

    def dvds_human(self, s):
        return np.interp(s, self.s, self._dvh)

    def v_plan(self, s):
        """Target speed at s: the human's (smoothed, stop dips bridged), capped by the curve limit."""
        return np.interp(s, self.s, self._v_plan)

    def dvds_plan(self, s):
        return np.interp(s, self.s, self._dvds)

    def a_human(self, s):
        """The human's acceleration where it passed s (smoothed over 3 m)."""
        return np.interp(s, self.s, self._a_h)

    def v_curve(self, s):
        """Highest speed at s that keeps the path's lateral acceleration under the curve limit ahead."""
        return np.interp(s, self.s, self._v_curve)

    def s_at_time(self, t_us):
        return float(np.interp(t_us, self.t_us, self.s_t))

    def project(self, xy, yaw, t_hint_us=None, max_head=math.radians(60), s_window=None):
        """(s0, d0, psi0) of a rig position/heading; nearest heading-compatible foot point, ties -> time hint.
        s_window=(lo, hi): only path points with lo <= s <= hi (continuity when tracking a moving car)."""
        pr = self.project_full(xy, yaw, t_hint_us, max_head, s_window)
        return None if pr is None else pr[:3]

    def project_full(self, xy, yaw, t_hint_us=None, max_head=math.radians(60), s_window=None):
        """project() plus `along`: how far the point lies beyond the path's first/last point along it (0 inside;
        > 0 past the end, < 0 before the start), where the foot point is clamped to an end."""
        P = np.stack([self.x, self.y], 1)
        A, B = P[:-1], P[1:]
        ab = B - A
        L2 = (ab * ab).sum(1)
        u = np.clip(((xy - A) * ab).sum(1) / np.maximum(L2, 1e-12), 0, 1)
        foot = A + u[:, None] * ab
        dist = np.hypot(*(xy - foot).T)
        hd = np.abs(_wrap(self.yaw[:-1] - yaw))
        dist = np.where(hd < max_head, dist, np.inf)
        if s_window is not None:
            dist = np.where((self.s[1:] >= s_window[0]) & (self.s[:-1] <= s_window[1]), dist, np.inf)
        if not np.isfinite(dist).any():
            return None
        if t_hint_us is not None:
            s_hint = self.s_at_time(t_hint_us)
            sj = self.s[:-1] + u * np.sqrt(L2)
            dist = dist + 1e-3 * np.abs(sj - s_hint)    # tiny tie-break toward the time-synced point
        j = int(np.argmin(dist))
        s0 = float(self.s[j] + u[j] * math.sqrt(L2[j]))
        _, _, _, yq, _ = self.at(s0)
        n = np.array([-math.sin(yq), math.cos(yq)])
        x0, y0, _, _, _ = self.at(s0)
        d0 = float((xy - np.array([x0, y0])) @ n)
        psi0 = float(_wrap(yaw - yq))
        along = 0.0
        if (j == len(L2) - 1 and u[j] >= 1.0) or (j == 0 and u[j] <= 0.0):
            along = float((xy - np.array([x0, y0])) @ np.array([math.cos(yq), math.sin(yq)]))
        return s0, d0, psi0, along


@dataclasses.dataclass
class Candidate:
    name: str
    T: float
    hold: float = 0.0
    dv: float = 0.0
    stop: bool = False
    yield_b: float = 0.0          # > 0: also keep behind the actors earlier candidates hit, braking at most this hard
    fast: bool = False            # merge in T exactly, without stretching it for comfort
    d_target: float = 0.0         # merge onto this sideways offset from the human path instead of 0 (left +)
    wait: float = 0.0             # > 0: stop like 'stop', then go again this long after t0


def candidates(p: Params) -> list[Candidate]:
    c = [Candidate("default", p.T_default)]
    c += [Candidate(f"T{T:g}", T) for T in p.T_alts]
    c += [Candidate(f"fast{T:g}", T, fast=True) for T in p.T_fast]
    c += [Candidate(f"hold{p.hold_s:g}", p.T_default, hold=p.hold_s)]
    c += [Candidate(f"slow{dv:g}", p.T_default, dv=dv) for dv in p.speed_drops]
    c += [Candidate(f"yield{b:g}", p.T_default, yield_b=b) for b in p.yield_decels]
    c += [Candidate(f"wait{w:g}", p.T_default, wait=w) for w in p.wait_s]
    c += [Candidate("stop", p.T_default, stop=True)]
    return c


@dataclasses.dataclass
class PlanResult:
    ok: bool
    name: str
    t_us: int
    s0: float
    d0: float
    psi0: float
    v0: float
    traj: Trajectory | None           # 65 rig poses, local frame, index 0 = now
    checks: dict
    tried: list


class Teacher:
    """Recovery planner bound to one rollout (its GT, logged actors and map)."""

    def __init__(self, rollout, p: Params | None = None):
        self.p = p or Params()
        # test hook for ablations: PLANNER_SET="acc_model=0,look_ahead=0" overrides Params fields (bools / floats)
        import os
        for kv in filter(None, os.environ.get("PLANNER_SET", "").split(",")):
            k, v = kv.split("=")
            cur = getattr(self.p, k)
            setattr(self.p, k, (v not in ("0", "false", "False")) if isinstance(cur, bool) else type(cur)(v))
        self.R = rollout
        self.cfg = rollout.cfg
        self.sim = SimulationResult.from_scenario_input(rollout.inp, rollout.cfg)
        self.gt = GTPath(rollout.gt_rig(), self.p)
        self.r2a = rollout.rig_to_aabb
        self.ego_raabb = self.sim.actor_trajectories["EGO"].raabb
        self.ts_set = set(int(t) for t in self.sim.timestamps_us)
        gt_aabb = self.sim.ego_recorded_ground_truth_trajectory
        self.gt_line = gt_aabb.to_linestring()
        self.gt_len = self.gt_line.length
        self.gt_end_dir = _end_direction(self.gt_line)
        self.vmap = self.sim.vec_map
        self._vm = SimpleNamespace(vec_map=self.vmap)
        self._gt_edge = {}
        # logged actors (AABB centre, box size) for the lead-vehicle gap in the speed profile
        self.ego_L, self.ego_W = float(self.ego_raabb.size_x), float(self.ego_raabb.size_y)
        self._acts, self._act_ids = [], []
        for aid, rt in self.sim.actor_trajectories.items():
            if aid == "EGO" or len(rt.timestamps_us) == 0:
                continue
            self._acts.append((np.asarray(rt.timestamps_us, dtype=np.int64), np.asarray(rt.positions, dtype=np.float64)[:, :2],
                               float(rt.raabb.size_x), float(rt.raabb.size_y)))
            self._act_ids.append(aid)
        self._act_index = {a: i for i, a in enumerate(self._act_ids)}
        self._act_cache = {}
        from scipy.spatial import cKDTree
        self._gt_tree = cKDTree(np.stack([self.gt.x, self.gt.y], 1))
        self.stop_kind = self._classify_stops()

    def _clear_margin(self, aid: str) -> float:
        """Gap a label must keep to road user `aid` (ahead or beside): clear_vru for pedestrians / cyclists, else
        clear_vehicle, but never more than the human's own smallest gap to it - 0.05 m (where the human squeezed
        past a parked car at 0.25 m, the label may too)."""
        if getattr(self, "_hclear", None) is None:
            self._hclear = self._human_clearances()
        i = self._act_index.get(aid)
        L, W = (self._acts[i][2], self._acts[i][3]) if i is not None else (5.0, 2.0)
        m = self.p.clear_vru if (L <= 2.5 and W <= 1.3) else self.p.clear_vehicle
        return float(np.clip(min(m, self._hclear.get(aid, float("inf")) - 0.05), 0.0, m))

    def _human_clearances(self) -> dict:
        """Smallest box-to-box gap the human's own recorded drive kept to each road user (official boxes)."""
        gt_tr = self.R.gt_rig()
        tg = np.asarray(gt_tr.timestamps_us, dtype=np.int64)
        ts = sorted(t for t in self.ts_set if tg[0] <= t <= tg[-1])
        out = {}
        if not ts:
            return out
        polys = self._aabb_traj(ts, [gt_tr.interpolate_pose(int(t)) for t in ts]).to_polygons()
        for t, poly in zip(ts, polys):
            try:
                apg = self.sim.actor_polygons.get_polygons_at_time(int(t))
            except ValueError:                           # a tick a few ms outside a logged track (bae463d3, d2715023)
                continue
            for j in apg.str_tree.query(poly, predicate="dwithin", distance=1.0):
                aid = apg.agent_ids[j]
                if aid != "EGO":
                    out[aid] = min(out.get(aid, float("inf")), float(poly.distance(apg.bbox_polygons[j])))
        return out

    def _actors_at(self, t: int):
        """Frenet (s, d) of every logged actor's box centre at time t (NaN when absent), plus box sizes."""
        if t not in self._act_cache:
            n = len(self._acts)
            xy = np.full((n, 2), np.nan)
            LW = np.zeros((n, 2))
            for i, (ts, p, L, W) in enumerate(self._acts):
                LW[i] = (L, W)
                if ts[0] <= t <= ts[-1]:
                    xy[i] = (np.interp(t, ts, p[:, 0]), np.interp(t, ts, p[:, 1]))
            s_a = np.full(n, np.nan)
            d_a = np.full(n, np.nan)
            ok = np.isfinite(xy[:, 0])
            if ok.any():
                _, j = self._gt_tree.query(xy[ok])
                yaw = self.gt.yaw[j]
                tx, ty = np.cos(yaw), np.sin(yaw)
                rx, ry = xy[ok, 0] - self.gt.x[j], xy[ok, 1] - self.gt.y[j]
                s_a[ok] = self.gt.s[j] + rx * tx + ry * ty
                d_a[ok] = -rx * ty + ry * tx
            self._act_cache[t] = (s_a, d_a, LW)
        return self._act_cache[t]

    def _lead(self, t: int, s_rig: float, d_lo: float, d_hi: float):
        """Nearest actor ahead whose box overlaps the lateral band [d_lo, d_hi] swept by the ego:
        (gap bumper-to-bumper along the path, actor speed along the path, actor index) or None."""
        s_a, d_a, LW = self._actors_at(t)
        s_e = s_rig + float(self.r2a.vec3[0])
        half = 0.5 * (self.ego_W + LW[:, 1]) - 0.1          # the boxes really overlap sideways (a parked car at the
                                                             # curb 2.6 m off is not a lead, 08_pedestrian_yield)
        rear = s_a - 0.5 * LW[:, 0]
        front_e = s_e + 0.5 * self.ego_L
        s_prev, _, _ = self._actors_at(t - TICK_US)
        v_all = np.where(np.isfinite(s_prev), (s_a - s_prev) / DT, 0.0)
        # v3p: a road user coming toward us is not a car to follow (the label braked for oncoming car 107 while it
        # was still near the centre line, g0_D_24); a head-on conflict is the collision check's and the yield's job
        m = (np.isfinite(s_a) & (d_a > d_lo - half) & (d_a < d_hi + half) & (rear > s_e) & (rear - front_e < 80.0)
             & ((v_all > -1.0) | (not self.p.oncoming_not_lead)))
        if not m.any():
            return None
        i = int(np.flatnonzero(m)[np.argmin(rear[m])])
        gap = float(rear[i] - front_e)
        return gap, max(float(v_all[i]), 0.0), i

    def _lead_accel(self, t: int, i: int) -> float:
        """The lead's acceleration along the path over the last 0.5 s (0 if unknown)."""
        s_now, _, _ = self._actors_at(t)
        s_1, _, _ = self._actors_at(t - TICK_US)
        s_5, _, _ = self._actors_at(t - 5 * TICK_US)
        s_6, _, _ = self._actors_at(t - 6 * TICK_US)
        if not (np.isfinite(s_now[i]) and np.isfinite(s_1[i]) and np.isfinite(s_5[i]) and np.isfinite(s_6[i])):
            return 0.0
        v_now, v_then = (s_now[i] - s_1[i]) / DT, (s_5[i] - s_6[i]) / DT
        return float((v_now - v_then) / (4 * DT))

    @staticmethod
    def _cah(gap: float, v: float, v_l: float, a_l: float) -> float:
        """Constant-acceleration heuristic (Kesting et al. 2010, eq. 4): the acceleration that just avoids a collision
        if the lead keeps its acceleration a_l (already capped at a_max)."""
        gap = max(gap, 0.1)
        if v_l > 0.1 and v_l * (v - v_l) <= -2.0 * gap * a_l:
            return v * v * a_l / (v_l * v_l - 2.0 * gap * a_l)
        return a_l - (max(v - v_l, 0.0) ** 2) / (2.0 * gap)

    def _human_gap(self, t: int, i: int) -> float:
        """Gap the human kept at time t to actor i, if that actor was in the human's lane ahead of it."""
        s_a, d_a, LW = self._actors_at(t)
        if not np.isfinite(s_a[i]) or abs(d_a[i]) > 0.5 * (self.ego_W + LW[i, 1]) + 0.3:
            return float("inf")
        s_h = self.gt.s_at_time(t) + float(self.r2a.vec3[0])
        g = float(s_a[i] - 0.5 * LW[i, 0] - (s_h + 0.5 * self.ego_L))
        return g if g > 0 else float("inf")

    # ----- geometry checks -------------------------------------------------------------------
    def _aabb_traj(self, times_us, rig_poses):
        aabb = [rp @ self.r2a for rp in rig_poses]
        return RenderableTrajectory.from_trajectory(
            Trajectory.from_poses(timestamps=np.asarray(times_us, dtype=np.uint64), poses=aabb), self.ego_raabb)

    def _edge(self, pose_aabb: Pose, poly) -> tuple[bool, float]:
        """(covered_by_lanes, distance to the nearest same-level road edge), official offroad helpers."""
        if self.vmap is None:
            return True, float("inf")
        xyzh = np.array([*pose_aabb.vec3, pose_aabb.yaw()])
        lanes = self.vmap.get_current_lane(xyzh, max_dist=6, max_heading_error=2 * np.pi)
        if any(_get_lane_polygon(l).contains(poly) for l in lanes):
            return True, float("inf")
        if len(lanes) > 1:
            u = shapely.ops.unary_union([_get_lane_polygon(l) for l in lanes])
            if u.contains(poly):
                return True, float("inf")
        return False, float(_closest_road_edge_distance_2d(self._vm, xyzh, poly))

    def _edge_now(self, t_us: int, rig_pose: Pose) -> float:
        """The car's own box distance to the nearest road edge (inf where lanes cover it)."""
        pa = rig_pose @ self.r2a
        poly = RenderableTrajectory.from_trajectory(
            Trajectory.from_poses(timestamps=np.array([t_us], dtype=np.uint64), poses=[pa]), self.ego_raabb).to_polygons()[0]
        cov, d = self._edge(pa, poly)
        return float("inf") if cov else d

    def _s_of(self, rig_pose: Pose) -> float:
        """Arc length on the human path of a rig pose (nearest path sample + its tangent)."""
        xy = np.asarray(rig_pose.vec3[:2], dtype=float)
        _, j = self._gt_tree.query(xy)
        return float(self.gt.s[j] + (xy[0] - self.gt.x[j]) * math.cos(self.gt.yaw[j]) + (xy[1] - self.gt.y[j]) * math.sin(self.gt.yaw[j]))

    def _gt_edge_same_place(self, rig_pose: Pose) -> float:
        """Edge distance of the human's box where the human was at the same place (arc length) as this rig pose."""
        s = self._s_of(rig_pose)
        t = int(np.interp(s, self.gt.s_t, self.gt.t_us))
        return self._gt_edge_dist(t - t % 10_000)

    def _gt_edge_dist(self, ts: int) -> float:
        if ts not in self._gt_edge:
            gt = self.sim.ego_recorded_ground_truth_trajectory
            pose = gt.interpolate_pose(ts)
            poly = RenderableTrajectory.from_trajectory(
                Trajectory.from_poses(timestamps=np.array([ts], dtype=np.uint64), poses=[pose]), self.ego_raabb).to_polygons()[0]
            cov, d = self._edge(pose, poly)
            self._gt_edge[ts] = float("inf") if cov else d
        return self._gt_edge[ts]

    def check(self, times_us, rig_poses, horizon: int = NCHK, d_edge0: float = float("inf")) -> dict:
        """Every check over the whole label (p.edge_horizon = 6.4 s), as long as it stays within the recording (in
        time and along the path; beyond it the label is made up and masked from the loss). The model learns all 6.4 s,
        so a label that runs into crossing pedestrians after 3.5 s is a bad target even if the controller only
        tracks 1-3.5 s of it (08_pedestrian_yield); and a road edge the human path itself touches (the map's edge
        can cross it at a corner) must be seen early enough to keep off it (13_offroad_small_drift). `horizon` is
        the minimum checked whatever the recording (3.5 s). `d_edge0`: the car's own edge distance at t0; if it is
        already inside the margin, the first p.edge_start_s use that distance - p.edge_start_tol instead (v3o:
        otherwise every candidate failed at the first tick and the state got no label, 37 of 56 edge drops)."""
        tr = self._aabb_traj(times_us, rig_poses)
        k_start = int(round(self.p.edge_start_s / DT))
        m_start = min(self.p.edge_margin, max(d_edge0 - self.p.edge_start_tol, 0.0))
        polys = tr.to_polygons()
        out = {"collision": False, "clearance": False, "offroad": False, "edge": False, "corridor": 0.0, "first_fail": None,
               "hit": [], "min_gap": float("inf")}
        t_rec_end = int(self.gt.t_us[-1])
        for k in range(min(max(horizon, self.p.edge_horizon), len(polys))):
            if k >= horizon and (int(times_us[k]) > t_rec_end or self._s_of(rig_poses[k]) > self.gt.L_rec):
                break                                    # past the recording (in time or along the path): made-up path,
                                                         # masked from the loss too
            ts = int(times_us[k])
            poly = polys[k]
            # corridor (official lateral rule at the box centre); not past the end of the recorded path, where the
            # official line runs straight on along the end direction while a curve goes on curving (every moving
            # candidate 'left the corridor' 3 s ahead near the end of a curved recording, v3n 04_offroad)
            if self._s_of(rig_poses[k]) <= self.gt.L_rec:
                lat = _lateral_distance_to_gt(self.gt_line, poly.centroid, self.gt_len, self.gt_end_dir)
                out["corridor"] = max(out["corridor"], float(lat))
                if lat > self.p.corridor_max and out["first_fail"] is None:
                    out["first_fail"] = ("corridor", k)
            if ts in self.ts_set:
                apg = self.sim.actor_polygons.get_polygons_at_time(ts)
                hit, close = [], []
                pa = tr.get_pose(k)
                hx, hy = math.cos(float(pa.yaw())), math.sin(float(pa.yaw()))
                cx, cy = float(pa.vec3[0]), float(pa.vec3[1])
                for j in apg.str_tree.query(poly, predicate="dwithin", distance=self.p.clear_vru):
                    aid = apg.agent_ids[j]
                    if aid == "EGO":
                        continue
                    ap = apg.bbox_polygons[j]
                    gap = float(poly.distance(ap))
                    if gap <= 0.0:
                        hit.append(aid)
                        continue
                    ac = ap.centroid
                    if (ac.x - cx) * hx + (ac.y - cy) * hy < -0.5 * self.ego_L:
                        continue                             # behind the car: contact only
                    out["min_gap"] = min(out["min_gap"], gap)
                    if gap < self._clear_margin(aid):
                        close.append(aid)
                if hit:
                    if not out["collision"]:
                        out["hit"] = hit                     # actors touched first
                    out["collision"] = True
                    out["first_fail"] = out["first_fail"] or ("collision", k)
                elif close:
                    if not out["collision"] and not out["clearance"]:
                        out["hit"] = close                   # too close: yield candidates treat them like a contact
                    out["clearance"] = True
                    out["first_fail"] = out["first_fail"] or ("clearance", k)
            pose_aabb = tr.get_pose(k)
            cov, d_edge = self._edge(pose_aabb, poly)
            if not cov:
                if d_edge < 1e-3:
                    out["offroad"] = True
                    out["first_fail"] = out["first_fail"] or ("offroad", k)
                elif (d_edge < (m_start if k < k_start else self.p.edge_margin)
                      and d_edge < self._gt_edge_same_place(rig_poses[k]) - self.p.gt_edge_slack):
                    out["edge"] = True
                    out["first_fail"] = out["first_fail"] or ("edge", k)
        out["pass"] = out["first_fail"] is None
        return out

    # ----- trajectory construction ------------------------------------------------------------
    def _classify_stops(self) -> list[str]:
        """Why the human stopped, per GT stop (survey of 300 train scenes, 10-08: 85 stops; 35 behind a car
        2-6 m ahead, 50 with no car ahead, 46 of them 2 m (median) short of a map wait line):
          end    the recording ends stopped: always stop there
          queue  a car within 10 m ahead in the human's lane: no stop point, the lead-car gap does it
          sign   no car ahead, a STOP sign (map, R1_STOP) within 30 m: stop like `line`; after the human left,
                 still stop 1 s
          line   no car ahead (signal, sign, crosswalk, yield line): stop whenever the ego gets there before the
                 human moved off again (the signal is not in the data; the human's departure is the only
                 evidence of green)"""
        from trajdata.maps.vec_map_elements import MapElementType
        signs = []
        if self.vmap is not None:
            signs = [np.asarray(e.position, dtype=float)[:2] for e in self.vmap.elements.get(MapElementType.TRAFFIC_SIGN, {}).values()
                     if "R1_STOP" in str(e.sign_type)]
        kinds = []
        for (ta, tb, ss) in self.gt.stops:
            if tb == np.iinfo(np.int64).max:
                kinds.append("end")
                continue
            tm = int(ta + 300_000)
            tm -= tm % TICK_US
            s_a, d_a, LW = self._actors_at(tm)
            front = ss + float(self.r2a.vec3[0]) + 0.5 * self.ego_L
            gap = s_a - 0.5 * LW[:, 0] - front
            lead = np.isfinite(s_a) & (np.abs(d_a) < 0.5 * (self.ego_W + LW[:, 1]) + 0.3) & (gap > -1.0) & (gap < 10.0)
            if lead.any():
                kinds.append("queue")
                continue
            X, Y, _, YAW, _ = self.gt.at(front)
            h = np.array([math.cos(float(YAW)), math.sin(float(YAW))])
            sign = False
            for pos in signs:
                rel = pos - np.array([float(X), float(Y)])
                if -5.0 < float(rel @ h) < 30.0 and abs(float(rel @ np.array([-h[1], h[0]]))) < 15.0:
                    sign = True
            kinds.append("sign" if sign else "line")
        return kinds

    def _stop_point(self, t: int, s: float, served: set, late: dict | None = None) -> tuple[float | None, int | None]:
        """Nearest place ahead where the ego must stand still at time t: (s_stop, stop index) or (None, None).
        A queue stop counts only while the human still stands there (v3o: with the lead-car gap alone, a car that
        stood with the human crept 6-13 m into the queue, 86d06a78, a7733a20). `late` (from _late_stops): stops the
        car had passed by a little at t0 while the human stood there -> the place where the car stands instead."""
        best, bi = None, None
        for i, ((ta, tb, ss), kind) in enumerate(zip(self.gt.stops, self.stop_kind)):
            if late and i in late:
                ss = late[i]
            elif ss < s - 0.5:
                continue
            active = kind == "end" or t < tb or (kind == "sign" and i not in served)
            if active and (best is None or ss < best):
                best, bi = ss, i
        return best, bi

    def _late_stops(self, t_us: int, s0: float, v0: float) -> tuple[dict, bool]:
        """Line / sign / end stops where the human stands at t0 and the car is already past the stop point by more
        than 0.5 m (v3o). Up to p.stop_past_max past: {stop index: place to stand}, braking about 2.5 m/s^2 after
        0.3 s. Farther past, or so fast that it would stand more than p.stop_past_max + 3 m past the stop (the car
        is in the junction while the human waits): flagged, True (no label)."""
        late, far = {}, False
        for i, ((ta, tb, ss), kind) in enumerate(zip(self.gt.stops, self.stop_kind)):
            if kind == "queue" or not (ta <= t_us < tb) or ss >= s0 - 0.5:
                continue
            s_stand = s0 + v0 * v0 / (2 * self.p.b_stop) + 0.3 * v0 + 0.05
            if ss >= s0 - self.p.stop_past_max and s_stand - ss <= self.p.stop_past_max + 3.0:
                late[i] = s_stand
            else:
                far = True
        return late, far

    def _pullaway_accel(self, t: int, s: float, v: float, served: set) -> float | None:
        """The human's acceleration at speed v in its pull-away from a stop it has left by time t (v3o), while the car
        is between 5 m before that stop and where the human's pull-away ended and is slower than the speed it reached
        there. None if no such pull-away applies."""
        best = None
        for i, ((ta, tb, ss), kind) in enumerate(zip(self.gt.stops, self.stop_kind)):
            pa = self.gt.pullaway[i]
            if pa is None or t < tb or (kind == "sign" and i not in served):
                continue
            V, A, v_end, s_end = pa
            if not (ss - 5.0 <= s <= s_end) or v >= v_end:
                continue
            a = float(np.interp(v, V, A))
            best = a if best is None else max(best, a)
        return best

    def _brake_reason(self, t_us: int, s0: float, v0: float, culprits) -> bool:
        """A wait / stop label needs a visible reason (v3o; a wait label braked 124 -> 76 km/h for a car 27 m
        behind, 578cf5b9): an active stop point within reach, a stop the car has just passed, or a road user an
        earlier candidate hit or came too close to that is not wholly behind the car at t0."""
        late, _ = self._late_stops(t_us, s0, v0)
        if late:
            return True
        ss, _ = self._stop_point(t_us, s0, set())
        if ss is not None and ss - s0 <= max(10.0, v0 * 6.4):
            return True
        s_a, _, LW = self._actors_at(t_us)
        s_e = s0 + float(self.r2a.vec3[0])
        return any(np.isfinite(s_a[i]) and s_a[i] + 0.5 * LW[i, 0] >= s_e - 0.5 * self.ego_L for i in culprits)

    def _yield_accel(self, t: int, s: float, v: float, vt: float, d_est: float, culprits, b: float):
        """IDM acceleration that keeps the ego behind each culprit actor (an actor an earlier candidate hit, e.g.
        a car cutting in), whatever its lane, while it is within one lane of the ego's path and not wholly
        behind the ego. Capped at -b. None if no culprit applies."""
        p = self.p
        s_a, d_a, LW = self._actors_at(t)
        s_prev, _, _ = self._actors_at(t - TICK_US)
        s_e = s + float(self.r2a.vec3[0])
        best = None
        for i in culprits:
            if not np.isfinite(s_a[i]):
                continue
            if s_a[i] + 0.5 * LW[i, 0] < s_e - 0.5 * self.ego_L:        # wholly behind: braking cannot help
                continue
            if abs(d_a[i] - d_est) > 0.5 * (self.ego_W + LW[i, 1]) + p.yield_lat:
                continue
            gap = float(s_a[i] - 0.5 * LW[i, 0] - (s_e + 0.5 * self.ego_L))
            v_a = max(0.0, float((s_a[i] - s_prev[i]) / DT)) if np.isfinite(s_prev[i]) else 0.0
            # s* >= s0 (standard IDM; v3o: unclamped, a much faster actor made s* negative and the label braked)
            s_star = p.idm_s0 + max(0.0, v * p.idm_T + v * (v - v_a) / (2 * math.sqrt(p.a_max * p.b_stop)))
            a_c = p.a_max * (1 - (s_star / max(gap, 0.1)) ** 2)
            best = a_c if best is None else min(best, a_c)
        return None if best is None else max(best, -b)

    def _speed_profile(self, t_us: int, s0: float, v0: float, a0: float, c: Candidate, d0: float = 0.0, culprits=()):
        p, gt = self.p, self.gt
        v, a, s = max(v0, 0.0), a0, s0
        S, V, A = [], [], []
        # a STOP sign the ego is already standing at counts as served (the planner keeps no memory between
        # re-plans; without this the car would wait 1 s again at every re-plan)
        served = {i for i, ((_, _, ss), kind) in enumerate(zip(gt.stops, self.stop_kind))
                  if kind == "sign" and ((abs(s0 - ss) < 1.5 and v0 < 0.5) or s0 >= ss - 0.3)}
        # (v3p: also once the car has reached the sign's stop point: rolling away from it at walking speed after
        # its stop, a re-plan made it stand 1 s again, g0_A_04's planner drive)
        late, _ = self._late_stops(t_us, s0, v0)
        dep_max = 0.0                                    # the human's pull-away acceleration the label used (bounds)
        waited = 0.0
        leads = set()                                    # cars whose gap rule actually lowered the speed (for figures)
        for k in range(1, NK + 1):
            t = t_us + k * TICK_US
            stopping = c.stop or (c.wait > 0 and k * DT <= c.wait)
            ss, si = self._stop_point(t, s, served, late)
            vt = 0.0 if stopping else max(0.0, float(gt.v_plan(s)) - c.dv)
            # the human's speed change at this place fed forward (v3n): with only the 2.5 s relaxation the label
            # braked ~2 s later than the human into a slowing queue (10_collision_check_picks_slow) and pulled out
            # of a turn at 22 km/h where the human reached 50 (14_left_turn_7kmh)
            ff = v * float(gt.dvds_plan(s)) if (p.ff_speed and not stopping) else 0.0
            # v3p: approaching a stop that is still active, follow the human's own approach (its speed at each place,
            # stop dip NOT bridged): with the bridged target the label sped up toward a stop 1.5 m ahead and then
            # braked at -4 m/s^2 where the human eased in (g0_A_04). The stop rule below still decides where to stand.
            near_stop = (p.stop_approach_human and not stopping and ss is not None and si not in late and s < ss
                         and ss - s < 80.0)
            if near_stop:
                vt = min(vt, max(0.0, float(gt.v_human_smooth(s)) - c.dv))
                ff = v * float(gt.dvds_human(s)) if p.ff_speed else 0.0
            a_h = float(gt.a_human(s))
            ad = float(np.clip(ff + (vt - v) / p.tau_v, min(p.a_min, a_h - p.a_rel_margin), max(p.a_max, a_h + p.a_rel_margin)))
            jerk = p.jerk
            # v3p: faster than the human was at this place: be at its speed at the places just ahead (a curve, a
            # slowdown), braking at most b_look. Only when faster (by 0.5 m/s), so a car at the human's speed still
            # brakes exactly where the human did (fed forward above), never earlier.
            vp_here = float(gt.v_plan(s)) - c.dv
            if p.look_ahead and not stopping and v > vp_here + 0.5:
                sa = s + np.arange(10.0, max(10.0, min(p.look_ahead_m, 3.0 * v)) + 1e-9, 2.0)
                va = np.maximum(gt.v_plan(sa) - c.dv, 0.0)
                slow = va < vp_here - 1.0                     # a real slowdown ahead of the human (curve, queue)
                if slow.any():
                    a_look = float(((va[slow] ** 2 - v * v) / (2.0 * (sa[slow] - s))).min())
                    if a_look < ad:
                        ad = max(a_look, -p.b_look)
                        jerk = max(jerk, p.jerk_react)
            if p.dep_follow and not stopping:
                a_dep = self._pullaway_accel(t, s, v, served)     # v3o: pull away as the human did
                if a_dep is not None and a_dep > ad:
                    ad, jerk = a_dep, max(jerk, p.jerk_react)
                    dep_max = max(dep_max, a_dep)
            # lead vehicle (visible): keep at least the gap the human kept to it at this time, else an IDM gap.
            # The lateral band covers the ego's path from its offset back to the GT path (rough merge shape).
            tau = k * DT - c.hold
            x = min(max(tau / max(c.T, 0.1), 0.0), 1.0)
            d_est = c.d_target + (d0 - c.d_target) * (1.0 - (10 * x**3 - 15 * x**4 + 6 * x**5))
            ld = self._lead(t, s, d_est, d_est)
            if ld is not None:
                gap, v_a, i = ld
                # s* >= s0 (standard IDM; v3o: a lead 18 m/s faster gave s* = -60 m and a_idm = -3.7 while the human
                # sped up, readiness audit speed-4)
                s_star = p.idm_s0 + max(0.0, v * p.idm_T + v * (v - v_a) / (2 * math.sqrt(p.a_max * p.b_stop)))
                g_h = self._human_gap(t, i)
                if g_h < s_star and v <= float(np.interp(t, gt.t_us, gt.v_t)) + 0.5:
                    s_star = max(g_h, p.idm_s0)                   # the human followed closer (at no lower speed): allow
                # gap term only (v3n): the free-road part is `ad` above; with IDM's own (v/vt)^4 term the label
                # settled 8-9 km/h below the car it followed (02_corridor_full_lane_88kmh)
                # ceiling = the free term's (v3o): with a_max alone a far lead (gap 55 m, s* 9-21 m) capped the label
                # below the human's own acceleration
                a_idm = max(p.a_max, a_h + p.a_rel_margin) * (1 - (s_star / max(gap, 0.1)) ** 2)
                # v3p: ACC model - where the plain IDM brakes harder than the constant-acceleration heuristic needs,
                # blend toward it (the gap still opens, but by easing off rather than a hard brake)
                a_cah = self._cah(gap, v, v_a, min(self._lead_accel(t, i), p.a_max)) if p.acc_model else -np.inf
                if a_idm < a_cah:
                    a_idm = ((1 - p.acc_cool) * a_idm
                             + p.acc_cool * (a_cah + p.b_stop * math.tanh((a_idm - a_cah) / p.b_stop)))
                if a_idm < ad:
                    if ad - a_idm > 0.3 and s <= gt.L_rec:     # for figures: this car really held the speed back
                        leads.add(i)
                    ad = max(a_idm, p.a_stop)
                    jerk = p.jerk_emerg if ad < p.a_hard else max(jerk, p.jerk_react)
            if c.yield_b > 0 and culprits:
                a_y = self._yield_accel(t, s, v, vt, d_est, culprits, c.yield_b)
                if a_y is not None and a_y < ad:
                    ad = a_y
                    jerk = p.jerk_emerg if ad < p.a_hard else max(jerk, p.jerk_react)
            if stopping:
                ad, jerk = max(-3.0, -v / DT), 1.0
            elif ss is not None:
                rem = ss - s
                if rem <= 0.05:
                    ad, jerk = max(p.a_stop, -v / DT), 10.0          # at the stop point: stand still
                else:
                    a_req = -v * v / (2 * rem)                       # constant decel that stops exactly at ss
                    if a_req < -0.5 * p.b_stop:
                        ad = max(min(ad, a_req), p.a_stop)
                        jerk = p.jerk_emerg if ad < p.a_hard else max(jerk, p.jerk_react)
                    else:
                        ad = min(ad, (math.sqrt(2 * p.b_stop * rem) - v) / p.tau_stop)
            a = float(np.clip(ad, a - jerk, a + jerk))
            v_new = max(0.0, v + a * DT)
            ds = 0.5 * (v + v_new) * DT
            if ss is not None and not stopping and s + ds > ss:    # never roll past a stop point
                ds, v_new = max(0.0, ss - s), 0.0
            s += ds
            v = v_new
            if si is not None and self.stop_kind[si] == "sign" and ss - s <= 0.05 and v <= 0.05:
                waited += DT
                if waited >= 1.0 - 1e-9:                         # stood 1 s at the STOP sign: go
                    served.add(si)
                    waited = 0.0
            S.append(s); V.append(v); A.append(a)
        self._leads_last = leads
        self._dep_last = dep_max
        return np.array(S), np.array(V), np.array(A)

    def _merge_len(self, d0, d1, d2, L0, x, V, comfort: bool):
        """Merge length: at least L0; when `comfort`, stretched (up to T_comf_max of driving) until the merge's
        own lateral acceleration v^2 |d''| stays under lat_comf."""
        if not comfort or self.p.lat_comf is None:
            return L0, quintic_coeffs(d0, d1, d2, L0)
        p = self.p
        k_max = min(len(x) - 1, int(round(p.T_comf_max / DT)) - 1)
        L_max = max(L0, float(x[k_max]) if len(x) else L0, p.L_min)
        L = L0
        while True:
            cc = quintic_coeffs(d0, d1, d2, L)
            xs = np.linspace(0.0, L, 60)
            _, _, dd = poly_eval(cc, xs, L + 1e-9)
            vs = np.interp(xs, x, V) if len(x) else np.full(len(xs), 0.0)
            if float(np.max(vs ** 2 * np.abs(dd))) <= p.lat_comf or L >= L_max:
                return L, cc
            L = min(L * 1.12, L_max)

    def _lateral_fn(self, s0, d0, psi0, S, c: Candidate, T_merge: float, V=None, d2: float = 0.0):
        """Frenet lateral offset as a function of arc distance x = s - s0: returns f(x) -> (d, d').
        d2: d''(0), the car's current curvature relative to the path (so the steering does not jump)."""
        p = self.p
        x = S - s0
        V = np.zeros(len(S)) if V is None else V
        L_min = p.L_min * T_merge / p.T_default
        if c.hold > 0:
            # hold: straighten to the current offset d0 over the first `hold` seconds, then merge
            k_h = int(round(c.hold / DT))
            Lh = max(x[k_h - 1], 1.0)
            ch = quintic_coeffs(0.0, math.tan(psi0), d2, Lh)
            k_m = min(len(S) - 1, k_h + int(round(T_merge / DT)) - 1)
            Lm, cm = self._merge_len(d0, 0.0, 0.0, max(x[k_m] - Lh, L_min), x[k_h:] - Lh, V[k_h:], not c.fast)

            def f(xx):
                xx = np.asarray(xx, dtype=float)
                dh, dh1, _ = poly_eval(ch, xx, Lh)
                dm, dm1, _ = poly_eval(cm, xx - Lh, Lm)
                return np.where(xx < Lh, dh + d0, dm), np.where(xx < Lh, dh1, dm1)
            f.L = (round(float(Lh), 1), round(float(Lm), 1))
            return f
        k_m = min(len(S) - 1, int(round(T_merge / DT)) - 1)
        dt_ = c.d_target
        Lm, cc = self._merge_len(d0 - dt_, math.tan(psi0), d2, max(x[k_m], L_min), x, V, not c.fast)

        def f(xx):
            d, d1, _ = poly_eval(cc, np.asarray(xx, dtype=float), Lm)
            return d + dt_, d1
        f.L = (0.0, round(float(Lm), 1))
        return f

    def _geom(self, s0, x, fd):
        """Positions and heading of the Frenet curve at arc distances x (analytic heading, no finite differences)."""
        X, Y, Z, YAW, K = self.gt.at(s0 + x)
        d, d1 = fd(x)
        px, py = X - np.sin(YAW) * d, Y + np.cos(YAW) * d
        yaw = YAW + np.arctan2(d1, 1.0 - K * d)
        return px, py, Z, yaw

    def build(self, t_us, pose: Pose, v0: float, a0: float, c: Candidate, alpha: float = 1.0, culprits=(),
              yaw_rate: float | None = None):
        """Trajectory for one candidate. alpha < 1 mixes in the ego's drift (oracle robustness test only).
        yaw_rate: the car's current yaw rate; the merge starts from its current curvature (None: from straight)."""
        xy = np.asarray(pose.vec3[:2], dtype=float)
        pr = self.gt.project_full(xy, float(pose.yaw()), t_us, self.p.proj_max_heading)
        if pr is None:
            return None, None
        s0, d0, psi0, along = pr
        if along < -0.3:
            return None, None                                       # behind the start of the recording
        if along > 0.3:
            # past the end of the path (a stopped recording ends here, or beyond the extension): the foot point is
            # clamped to the end, and a Frenet label would start that far behind the car (a 3 m jump, 118a3400).
            # Brake straight ahead instead.
            return self._straight_stop(t_us, pose, v0, a0, s0, d0, psi0)
        if self.gt.end_stopped and s0 >= self.gt.L_rec - 0.3:
            c = dataclasses.replace(c, stop=True)                   # already at/past a stopped end: stand still
        S, V, A = self._speed_profile(t_us, s0, v0, a0, c, d0, culprits)
        leads = sorted(self._act_ids[i] for i in self._leads_last)
        d2 = 0.0
        if yaw_rate is not None and v0 > 1.0:
            kp = float(self.gt.at(s0)[4])
            d2 = float(np.clip(yaw_rate / v0, -self.p.kappa_init_max, self.p.kappa_init_max)) - kp
        fd = self._lateral_fn(s0, d0, psi0, S, c, c.T, V, d2)
        if alpha < 1.0:
            fp = fd

            def fd(xx, fp=fp):
                d, d1 = fp(xx)
                xx = np.asarray(xx, dtype=float)
                return alpha * d + (1 - alpha) * (d0 + math.tan(psi0) * xx), alpha * d1 + (1 - alpha) * math.tan(psi0)
        x = np.r_[0.0, S - s0]
        px, py, pz, yaw = self._geom(s0, x, fd)
        yaw = np.unwrap(yaw)
        px[0], py[0], yaw[0] = xy[0], xy[1], float(pose.yaw())        # index 0 = current pose exactly
        # height = the recorded path's height at the same place (the runtime puts the ego on the ground mesh;
        # carrying the current height forward put the box metres under a ramp, see sim.ControllerSim)
        poses = [pose] + [Pose(np.array([px[k], py[k], pz[k]], dtype=np.float32), quat_yaw(float(yaw[k])))
                          for k in range(1, NK + 1)]
        times = np.array([t_us + k * TICK_US for k in range(NK + 1)], dtype=np.uint64)
        traj = Trajectory.from_poses(timestamps=times, poses=poses)
        # kinematics: the label's curvature from its Frenet description (path curvature from the recorded heading,
        # smooth; differentiating the label's own heading would pick up the spline's small wiggles), on a fine
        # arc grid. Exact offset-curve formula (Werling et al. 2010): kappa_path + d'' alone was off by 10-15 % in
        # tight turns with an offset, too high on the outside of a turn (a slow left turn had no candidate,
        # d1a25a99) and too low on the inside (10-08 v3l).
        xf = np.arange(0.0, max(float(x[-1]), 0.5) + 0.25, 0.25)
        df_, d1f = fd(xf)
        df_, d1f = np.asarray(df_, dtype=float), np.asarray(d1f, dtype=float)
        kp = self.gt.at(s0 + xf)[4]
        q = 1.0 - kp * df_
        tan_dth = d1f / q
        cos_dth = 1.0 / np.sqrt(1.0 + tan_dth ** 2)
        kf = ((np.gradient(d1f, xf) + (np.gradient(kp, xf) * df_ + kp * d1f) * tan_dth) * cos_dth ** 2 / q + kp) * cos_dth / q
        kap = np.interp(S - s0, xf, kf)
        lat = np.abs(V ** 2 * kap)
        # curvature limit: the action space's (0.19), or where the human path itself turns tighter (a slow left turn
        # needs 0.22-0.25 1/m, d1a25a99 / c0268e70), the human's own curvature + 0.03
        kap_lim = np.maximum(self.p.kappa_max, np.abs(self.gt.at(S)[4]) + 0.03)
        mv_ = V > 0.3
        kap_max = float(np.abs(kap[mv_]).max()) if mv_.any() else 0.0
        kap_excess = float((np.abs(kap) - kap_lim)[mv_].max()) if mv_.any() else -1.0
        lat_acc = float(lat.max()) if len(lat) else 0.0
        # lateral limit: 4 m/s^2, or where the human itself turned harder, what the human did there + 1 m/s^2
        lat_h = self.gt.v_human(S) ** 2 * np.abs(self.gt.at(S)[4])     # the human's own lateral acc at those places
        lat_lim = np.maximum(self.p.lat_acc_max, lat_h + self.p.lat_acc_margin)
        lat_excess = float((lat - lat_lim).max()) if len(lat) else -1.0
        comb = np.sqrt(lat ** 2 + A ** 2)                   # braking and steering at the same time
        comb_excess = float((comb - (lat_lim + 1.0)).max()) if len(lat) else -1.0
        # acceleration bounds apply to what the label commands, not to the car's current acceleration a0,
        # which the profile only relaxes away from (jerk limit)
        # jerk while moving (coming to a standstill ends the deceleration in one tick, as in a real car)
        aa, vv = np.r_[a0, A], np.r_[v0, V]
        mv = (vv[1:] > 0.5) & (vv[:-1] > 0.5)
        jerk_max = float(np.abs(np.diff(aa))[mv].max() / DT) if mv.any() else 0.0
        a_hi = max(self.p.a_max, a0, float(np.max(self.gt.a_human(S))) + self.p.a_rel_margin,  # where the human sped up harder
                   getattr(self, "_dep_last", 0.0))                                         # or pulled away harder (v3o)
        kin = {"lat_acc": lat_acc, "lat_excess": lat_excess, "a_min": float(A.min()), "a_max": float(A.max()), "jerk_max": jerk_max,
               "kappa_max": kap_max, "comb_max": float(comb.max()) if len(lat) else 0.0,
               "human_lat_max": float(lat_h.max()) if len(lat_h) else 0.0,
               "ok": (lat_excess <= 0.0 and comb_excess <= 1e-9 and kap_excess <= 1e-9
                      and A.min() >= min(self.p.a_stop, a0) - 1e-9 and A.max() <= a_hi + 1e-9)}
        # which motion limit failed first (for the figures' "candidates tried" line)
        kin["fail"] = (f"lateral acc {lat_acc:.2f} > {lat_acc - lat_excess:.2f}" if lat_excess > 0 else
                       f"combined acc {kin['comb_max']:.2f} over limit" if comb_excess > 1e-9 else
                       f"curvature {kap_max:.3f} > {kap_max - kap_excess:.3f}" if kap_excess > 1e-9 else
                       f"accel {A.min():.2f}..{A.max():.2f} outside bounds" if not kin["ok"] else None)
        info = {"s0": s0, "d0": d0, "psi0": psi0, "S": S, "V": V, "A": A, "fd": fd, "kin": kin, "leads": leads,
                "sig": (getattr(fd, "L", None), c.dv, c.stop, c.yield_b, c.d_target, c.wait, round(float(S[-1]), 1))}
        return traj, info

    def _straight_stop(self, t_us, pose: Pose, v0: float, a0: float, s0: float, d0: float, psi0: float):
        """Brake to a standstill along the car's heading (comfortable 3 m/s^2, jerk-limited from a0)."""
        p = self.p
        v, a, dist = max(v0, 0.0), a0, 0.0
        D, V, A = [], [], []
        for _ in range(NK):
            a = float(np.clip(max(-3.0, -v / DT), a - p.jerk_emerg, a + p.jerk_emerg))
            v_new = max(0.0, v + a * DT)
            dist += 0.5 * (v + v_new) * DT
            v = v_new
            D.append(dist); V.append(v); A.append(a)
        D, V, A = np.array(D), np.array(V), np.array(A)
        yaw = float(pose.yaw())
        x0, y0 = float(pose.vec3[0]), float(pose.vec3[1])
        z = float(self.gt.at(s0)[2])
        poses = [pose] + [Pose(np.array([x0 + math.cos(yaw) * D[k], y0 + math.sin(yaw) * D[k], z], dtype=np.float32),
                               quat_yaw(yaw)) for k in range(NK)]
        traj = Trajectory.from_poses(timestamps=np.array([t_us + k * TICK_US for k in range(NK + 1)], dtype=np.uint64),
                                     poses=poses)
        aa, vv = np.r_[a0, A], np.r_[v0, V]
        mv = (vv[1:] > 0.5) & (vv[:-1] > 0.5)
        kin = {"lat_acc": 0.0, "lat_excess": -p.lat_acc_max, "a_min": float(A.min()), "a_max": float(A.max()),
               "jerk_max": float(np.abs(np.diff(aa))[mv].max() / DT) if mv.any() else 0.0,
               "ok": bool(A.min() >= min(p.a_stop, a0) - 1e-9 and A.max() <= max(p.a_max, a0) + 1e-9)}
        S = s0 + D
        info = {"s0": s0, "d0": d0, "psi0": psi0, "S": S, "V": V, "A": A, "fd": None, "kin": kin,
                "sig": ("straight_stop",)}
        return traj, info

    def _edge_side(self, ts: int, rig_pose: Pose):
        """Which side is away from the road edge a candidate touched: +1 (left), -1 (right) or None. The box at that
        moment is moved 0.6 m to each side; the side that is covered by lanes, or else farther from the edge, wins."""
        yaw = float(rig_pose.yaw())
        n = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        score = {}
        for sgn in (1, -1):
            p = Pose(np.asarray(rig_pose.vec3, dtype=np.float32) + (0.6 * sgn * n).astype(np.float32), np.asarray(rig_pose.quat, dtype=np.float32))
            pa = p @ self.r2a
            poly = RenderableTrajectory.from_trajectory(
                Trajectory.from_poses(timestamps=np.array([ts], dtype=np.uint64), poses=[pa]), self.ego_raabb).to_polygons()[0]
            cov, d = self._edge(pa, poly)
            score[sgn] = float("inf") if cov else d
        if score[1] == score[-1]:
            return None
        return 1 if score[1] > score[-1] else -1

    def ground_z(self, pose: Pose, t_us: int | None = None):
        """Ground height under a rig pose: the recorded path's height at its projection (None if it has none)."""
        pr = self.gt.project(np.asarray(pose.vec3[:2], dtype=float), float(pose.yaw()), t_us, self.p.proj_max_heading)
        return None if pr is None else float(self.gt.at(pr[0])[2])

    def _stop_now(self, t_us: int, pose: Pose, v0: float) -> Trajectory:
        """Brake straight ahead to a standstill (used only when the ego cannot be placed on the GT path)."""
        v, s, xs = max(v0, 0.0), 0.0, [0.0]
        for _ in range(NK):
            v_new = max(0.0, v - 3.0 * DT)
            s += 0.5 * (v + v_new) * DT
            v = v_new
            xs.append(s)
        yaw = float(pose.yaw())
        x0, y0 = float(pose.vec3[0]), float(pose.vec3[1])
        poses = [pose] + [Pose(np.array([x0 + math.cos(yaw) * xs[k], y0 + math.sin(yaw) * xs[k], float(pose.vec3[2])], dtype=np.float32),
                               quat_yaw(yaw)) for k in range(1, NK + 1)]
        return Trajectory.from_poses(timestamps=np.array([t_us + k * TICK_US for k in range(NK + 1)], dtype=np.uint64), poses=poses)

    @staticmethod
    def _badness(chk: dict, kin_ok: bool) -> tuple:
        """Order failed candidates: no contact first, then no offroad, ..., then the latest first failure."""
        ff = chk.get("first_fail")
        k = ff[1] if ff else NCHK
        return (chk.get("collision", False), chk.get("offroad", False), chk.get("corridor", 0.0) > 3.8,
                chk.get("clearance", False), chk.get("edge", False), not kin_ok, -k)

    def _track(self, veh_row, traj: Trajectory):
        """Where the official controller actually takes the car on this plan over 3.5 s (shared MPC object), and
        how hard it really turns and brakes there: (times, rig poses, driven lateral acc, driven long. acc)."""
        import sim as S
        ctrl = getattr(self, "_ctrl", None)
        times, poses, s = S.track(veh_row, traj, NCHK, self.R.run_dir, ground=self.ground_z, controller=ctrl)
        self._ctrl = s.sys._controller
        X = np.asarray(s.states[1:], dtype=float)
        return [int(t) for t in times], poses, X[:, 3] * X[:, 5], X[:, 7]

    def _driven_kin_ok(self, poses, lat, lon) -> tuple[bool, float, float]:
        """The controller turns and brakes harder than the plan (it aims 1-2 s ahead): its lateral acceleration
        must stay within the label's limit + 0.5 (max(4, the human's there + 1)), braking+steering within +1.5."""
        s = np.array([self._s_of(p) for p in poses])
        lim = np.maximum(self.p.lat_acc_max, self.gt.v_human(s) ** 2 * np.abs(self.gt.at(s)[4]) + self.p.lat_acc_margin)
        comb = np.sqrt(lat ** 2 + lon ** 2)
        ok = bool(np.all(np.abs(lat) <= lim + 0.5) and np.all(comb <= lim + 1.5))
        return ok, float(np.abs(lat).max()), float(comb.max())

    def plan(self, t_us: int, pose: Pose, v0: float, a0: float = 0.0, alpha: float = 1.0,
             check_all: bool = False, yaw_rate: float | None = None, veh_row=None) -> PlanResult:
        """First candidate that passes every check (ok=True). If none passes, ok=False and the least bad
        candidate is returned (the oracle drives it; labelling drops the state).
        veh_row: the car's full state (controller-CSV row form). When given, a candidate that passes is also driven
        for 3.5 s by the official controller from that state and the path it really takes is checked the same way
        (the controller aims 1-2 s ahead and cuts into corners: a plan that passed could still leave the road,
        13_offroad_small_drift)."""
        tried = []
        best = None
        seen = set()                                    # a comfort-stretched merge can equal a longer T: check once
        culprits = []                                   # actors that earlier candidates ran into
        queue = candidates(self.p)
        away_side, away_added = None, False
        d_edge0 = self._edge_now(t_us, pose)
        s0_first = None
        soft = None                                     # v3p: (combined acc, result) of the least harsh merge that passed
        i = 0
        while i < len(queue):
            c = queue[i]
            i += 1
            if soft is not None and c.name not in ("T3", "T3.5", "T4"):
                return soft[1]                          # no gentler merge passed: the least harsh one stands
            if (not away_added and away_side is not None and c.d_target == 0.0
                    and (c.hold > 0 or c.dv > 0 or c.yield_b > 0 or c.wait > 0 or c.stop)):
                # following the human path touched a road edge: before slowing / stopping, try keeping off it
                queue[i - 1:i - 1] = [Candidate(f"away{o:g}", self.p.T_default, d_target=away_side * o) for o in self.p.away_offsets]
                away_added = True
                c = queue[i - 1]
            if c.yield_b > 0 and not culprits:
                continue
            if (c.wait > 0 or c.stop) and s0_first is not None and not self._brake_reason(t_us, s0_first, v0, culprits):
                continue
            traj, info = self.build(t_us, pose, v0, a0, c, alpha, culprits, yaw_rate)
            if traj is None:
                if self.gt.end_stopped:
                    return PlanResult(False, "stop_now", t_us, float("nan"), float("nan"), float("nan"), v0,
                                      self._stop_now(t_us, pose, v0), {}, tried)
                return PlanResult(False, "no_projection", t_us, float("nan"), float("nan"), float("nan"), v0, None, {}, tried)
            if s0_first is None:
                s0_first = info["s0"]
            if info["sig"] in seen:
                continue
            seen.add(info["sig"])
            times = [int(t) for t in traj.timestamps_us[1:]]
            rig = [traj.get_pose(i) for i in range(1, len(traj))]
            chk = self.check(times, rig, d_edge0=d_edge0)
            chk["kin"] = info["kin"]
            ok = chk["pass"] and info["kin"]["ok"]
            tried.append((c.name, ok, chk.get("first_fail") or ((info["kin"]["fail"], None) if info["kin"].get("fail") else None),
                          round(info["kin"]["lat_acc"], 2)))
            if ok and veh_row is not None and alpha >= 1.0:
                ex_t, ex_p, ex_lat, ex_lon = self._track(veh_row, traj)
                chk_ex = self.check(ex_t, ex_p, d_edge0=d_edge0)
                kin_ok, ex_lat_max, ex_comb_max = self._driven_kin_ok(ex_p, ex_lat, ex_lon)
                info["kin"]["driven_lat_max"], info["kin"]["driven_comb_max"] = ex_lat_max, ex_comb_max
                if not chk_ex["pass"] or not kin_ok:
                    ok = False
                    why = chk_ex.get("first_fail") or ("driven_kin", int(np.argmax(np.abs(ex_lat))))
                    tried[-1] = (c.name + "|mpc", False, why, tried[-1][3])
                    chk = {**chk_ex, "kin": info["kin"], "mpc": True}
            if ok:
                chk["profile"] = (info["S"], info["V"], info["A"])     # arc position, speed, accel per tick
                chk["culprits"] = [self._act_ids[i] for i in culprits]  # actors earlier candidates ran into
                chk["leads"] = info.get("leads", [])                     # cars whose gap lowered the label's speed
                chk["past_stop"] = self._late_stops(t_us, info["s0"], v0)[1]  # far past a stop the human waits at
                name = "stop_end" if info["sig"] == ("straight_stop",) else c.name
                res = PlanResult(True, name, t_us, info["s0"], info["d0"], info["psi0"], v0, traj, chk, tried)
                # v3p comfort at speed: a merge that needs more combined acceleration than max(3, the human's own lateral
                # there + 0.5) at >= 54 km/h stands only if no longer merge passes under it (g0_D_26)
                lim = max(self.p.comfort_comb, info["kin"].get("human_lat_max", 0.0) + 0.5)
                if (self.p.comfort_gate and alpha >= 1.0 and v0 >= self.p.comfort_v and c.name in ("default", "T3", "T3.5", "T4")
                        and info["kin"]["comb_max"] > lim):
                    tried[-1] = (c.name + "|harsh", True, ("comfort", None), tried[-1][3])
                    if soft is None or info["kin"]["comb_max"] < soft[0]:
                        soft = (info["kin"]["comb_max"], res)
                    continue
                return res
            for a in chk["hit"]:
                if a in self._act_index and self._act_index[a] not in culprits:
                    culprits.append(self._act_index[a])
            ff = chk.get("first_fail")
            if away_side is None and self.p.away_offsets and ff and ff[0] in ("offroad", "edge") and c.d_target == 0.0:
                away_side = self._edge_side(times[ff[1]], rig[ff[1]])
            bad = self._badness(chk, info["kin"]["ok"])
            if best is None or bad < best[0]:
                best = (bad, c.name, traj, info, chk)
            if not check_all and c.name == "default" and alpha < 1.0:
                break
        if soft is not None:
            return soft[1]
        _, name, traj, info, chk = best
        return PlanResult(False, f"none:{name}", t_us, info["s0"], info["d0"], info["psi0"], v0, traj, chk, tried)

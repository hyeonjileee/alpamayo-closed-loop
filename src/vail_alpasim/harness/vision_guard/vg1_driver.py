#!/usr/bin/env python3
"""VG1 vision guard for the G1 driver (SFT D414; design D409 / D413, longitudinal = cf_combo.py COMBO, lane change = LC4 of D408).
Runs inside the driver after the route guard (v5e), on every Drive call:
  every 4th call of a session (0.4 s): the vision module's outputs -> a light tracker (presence on > 0.6 at once, off after 2 samples
  < 0.4, 1 sample of coasting, values EMA 0.5) -> one decision, held until the next one; every call: the held decision re-times the plan
  the route guard sent (vg1_retime: same path, new timing) and the lane change / hold bends it toward the route.
Longitudinal (priority order): EMERGENCY (raw outputs: a lead ahead in my path - gap > 0, |lat| < 1.2 m, painted_lead filter - with TTC
  < 1.5 s on two decisions in a row -> -6 m/s^2 while TTC < 3 s); stopped (< 1 m/s; the CoC is not consulted): QUEUE GO (a lead stopped
  within 15 m in the last 3 s now moves > 1 m/s within 25 m -> follow it) / REAR GO (a follower < 15 m moving > 1.5 m/s and closing
  > 0.5 m/s -> up to its speed, <= 8 m/s); moving, not under a CoC stop / yield / pedestrian / nudge word: REAR FLOW (follower < 30 m
  closing > 0.5 m/s within 4 s -> +min(closing, 4) m/s) and BOOST (front clear - no lead, lead >= 40 m or faster - no car alongside,
  within 1 m of the route, no lane change, no plan braking within 3 s -> hj's speed adapter shape: x2.5 accel, +1 m/s^2 above 5 m/s,
  launch >= 3 m/s^2, <= 20 m/s, curve lat 2 m/s^2); every speed-up capped by the lead (IDM s0 2 m, T 1 s); otherwise the plan's speed.
Lateral (LC4): route 20 / 30 m ahead in the next lane (0.65-1.5 lane widths) for >= 3 decisions, or the car >= 1.5 m off the route with
  the plan not coming back; only a parallel route offset (10 m steps < 0.4 m, 10-40 m), target-side painted line seen, no stop line within
  30 m; start after two safe decisions in a row within 6 s (target lane exists; target-side front car: stopped -> beyond max(20, 3 s v),
  slower -> > 5 s to reach and > max(10, 1 s v), else > max(6, 0.8 s v); target-side rear car > 8 m and not within 4 s; nobody alongside;
  above 10 m/s no own-lane follower within max(5, 0.8 s v); side gaps at the module's 80 % lower bound); blend to the route over
  T = clip(max(sqrt(5.77 d / 3), 0.12 v), 1.5, 3.5) s (only while the car is within 1.5 lane widths of the route); abort before half way
  when unsafe, finish after; then a guard-style hold for 4 s
  (a pull of at most 1 m when the plan drifts > 1 m from the route, released when two fresh plans in a row keep the drift and the side is
  safe: the model's choice wins); 3 s cool-down.
With the route guard (v5e): the guard runs first; while its turn-follow is on, VG1 makes no speed-up, starts no lane change and aborts a
  running one (emergency braking stays); route projections use the guard's heading gate (JM_GUARD_HGATE); BOOST stays <= 16 m/s (the
  turn-follow's TF_VMAX) while the route bends > 45 deg within 60 m ahead. BOOST acceleration as hj's adapter: <= max(3, plan's own) m/s^2.
  A decision tick without a module output clears the held decision (the plan as sent).
Env: JM_VG1=1 (on), JM_VG1_LON=0/1 (default 1), JM_VG1_LC=0/1/shadow (default 1; shadow = the lane-change decisions run and are logged,
  the plan is never moved sideways and a start is dropped at once, so the drive is the LC-off drive), JM_VG1_EVERY=4.
  JM_VG1_RULES may add EDGE_NUDGE / EDGE_VETO (10-28, road-edge rules on the v1.5 module outputs; see EDGE_M below).
  Logs one json line per decision ("event": "vg1")."""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time

import numpy as np

import vg1_retime as RT

STOP_RE = re.compile(r"\b(?:red|yellow|stop sign|stop-controlled)(?:s|es)?\b", re.I)
GATE_RE = re.compile(r"\b(?:pedestrian|crosswalk|yield|stop sign|stop-controlled|nudge|cyclist|bicycle)(?:s|es)?\b", re.I)
LA = 4.8
X0 = 1.4
SLOTS = ("F0", "R0", "F1", "R1", "F-1", "R-1")
ON = os.environ.get("JM_VG1", "0") == "1"
LON = os.environ.get("JM_VG1_LON", "1") == "1"
LC_MODE = (os.environ.get("JM_VG1_LC", "1") or "1").strip().lower()
if LC_MODE not in ("0", "1", "shadow"):
    raise SystemExit(f"JM_VG1_LC={LC_MODE}: 0, 1 or shadow")
LC = LC_MODE in ("1", "shadow")
LC_APPLY = LC_MODE == "1"
EVERY = int(os.environ.get("JM_VG1_EVERY", "4"))
# SFT D417: rules on / off one by one. Default = the D416 run (COMBO).
RULES = set((os.environ.get("JM_VG1_RULES", "BOOST,REAR_GO,REAR_FLOW,QUEUE_GO,EMERGENCY") or "").replace(" ", "").upper().split(",")) - {""}
ESC_TTC, ESC_HOLD_TTC, ESC_VMAX, ESC_ROOM = 2.0, 3.0, 5.0, 10.0      # rear escape (rear_escape_cf.py): fire / hold TTC, own speed, max room
HGATE = float(os.environ.get("JM_GUARD_HGATE", "0") or 0) > 0.5
HGATE_COS = math.cos(math.radians(float(os.environ.get("JM_GUARD_HGATE_DEG", "90") or 90)))
# 10-28 (SFT D422 follow-up; OFFROAD_CATCH_V15.md): road-edge rules on the v1.5 x outputs
# (out["v15"], vision module vm_v1.5.pt = frozen v1.4 + x query). margin = dist_road_<side> (ego box centre to the road edge) - W/2; a side
# is near when margin < EDGE_M on two vision decisions in a row (held until the next decision; a decision without an output clears it).
#   EDGE_NUDGE: one side near, the other side's margin >= EDGE_OTHER, the sent plan's lateral offset 1-2 s ahead (car frame) not away from
#               that edge -> the plan moved EDGE_SHIFT m away along its own normal (min-jerk over 1.5 s, timing unchanged); not while the
#               guard's turn-follow is on (it owns the lateral)
#   EDGE_VETO:  the route guard's rule-P shift of a call is dropped when it moves the plan toward a near side (entrypoint wraps the guard)
EDGE_M, EDGE_OTHER, EDGE_SHIFT, EDGE_W2 = 0.3, 0.35, 0.3, 2.157 / 2
EDGE_ON = bool(RULES & {"EDGE_NUDGE", "EDGE_VETO", "EDGE_BARRIER"})
# 10-29 (EDGE_V4_CL.md): JM_VG1_EDGE_V4=1
# -> enter when the edge-side margin < 0.5 m on two decisions in a row (other side >= 0.35), shift 0.6 m, HOLD the side until that margin
# reads >= 0.8 m on two decisions in a row (a decision without an output keeps the hold and does not count); no extra averaging filter
# (EDGE_JITTER: the two-in-a-row entry + the 0.8 m exit already give 0 spurious releases; median3 removes 1 false-entry drive but enters
# 0.4 s later, e.g. 007fc5b6 0.3 s before its offroad instead of 0.7 s). Lane-change exception (any one -> release the hold, no shift):
#   a  the latest CoC asks for a lane change / merge / exit / ramp / turn toward the edge side (side word; merge / exit / ramp also without one)
#   b  the stored route has a lateral step >= 2 m toward the edge side within 60 m ahead (parallel directions, route_lane_correct.steps)
#   c  the sent plan is >= 2.5 m toward the edge side 3 s ahead (car frame) and vision sees a lane on that side
EDGE_V4 = (os.environ.get("JM_VG1_EDGE_V4", "0") or "0") == "1"
if EDGE_V4:
    EDGE_M, EDGE_SHIFT = 0.5, 0.6
EDGE_REL, EDGE_LC_STEP, EDGE_LC_AHEAD, EDGE_LC_PLAN = 0.8, 2.0, 60.0, 2.5
# 10-29 (EDGE2_LANE_CHANGE.md): JM_VG1_EDGE_MINV (m/s, default 0 = off) -> an edge2 hold may only
# START while the car's speed >= JM_VG1_EDGE_MINV (e0699821 entered at 0.1 m/s from a standstill and pushed the car half a lane over); a hold
# already on is not released by low speed, the exceptions are unchanged. "edge2s" = edge2 + JM_VG1_EDGE_MINV=3.0.
EDGE_MINV = float(os.environ.get("JM_VG1_EDGE_MINV", "0") or "0")
# 10-29 (EDGE3_441.md): JM_VG1_EDGE3=1 (default 0 = edge2s
# unchanged; needs JM_VG1_EDGE_V4=1) on the edge2 hold machine + the speed gate: a per-side EMA (0.5) of the margins over the 0.4 s decisions
# (a decision without an output keeps it; EDGE_JITTER: 0 false entries, entry lag +1 / +2 decisions) is the margin that enters, releases and
# checks the other side; enter when the EMA margin < 0.3 m on two decisions in a row and the other side's EMA >= 1.0 m; shift 0.3 m (was 0.6);
# release when the EMA margin >= 0.6 m, at a lane-change exception, or 2.0 s after the hold started (every call re-shifts the plan from where
# the car is, so the hold time bounds how far it moves: edge2s held 0bd5202f 3.6 s and the car went on into the next lane); after a release
# that side may not enter again for 4.0 s. "edge3" = edge2s + JM_VG1_EDGE3=1.
EDGE3 = (os.environ.get("JM_VG1_EDGE3", "0") or "0") == "1"
# 10-29 (SFT D422 follow-up;
# EDGE_BARRIER.md, offline screen edge_barrier_eval.py): RULES EDGE_BARRIER = a deficit-only barrier on the E6 road-edge margins, no hold and no
# fixed push (the edge rules' fixed push re-applied from the car built up into lane changes, edge2s 0bd5202f). At each vision decision the
# per-side EMA (0.5) box margin. At each call, for side s: the margin now = the decision's EMA margin corrected by the car's sideways move
# since that decision (route frame), minus the plan's largest sideways move toward s over 1.0-2.0 s ahead (route frame) = the plan's predicted
# margin mhat. A side is ARMED after two decisions in a row with mhat < 0.15 m, EMA margin < 0.8 m, the other side's EMA >= 1.0 m, speed
# >= 3 m/s, and the car not >= 0.2 m past the route away from s (a wrong E6 read cannot push the car on past the route); disarmed at a
# decision without risk, a lane-change exception (a CoC / b route step / c plan, as edge2), turn-follow, or 1.2 s without a vision output.
# While armed, each call moves the plan away from s by the deficit min(0.3, 0.15 - mhat) (min-jerk over 1.0 s, along the plan's normal):
# a plan that keeps >= 0.15 m is untouched, and the deficit is recomputed from the measured margin and the model's own plan at every call.
EB_A, EB_NEAR, EB_OTHER, EB_BUF, EB_CAP, EB_VMIN, EB_IN, EB_RAMP, EB_STALE = 0.5, 0.8, 1.0, 0.15, 0.3, 3.0, 0.2, 1.0, 1.2e6
EDGEB = "EDGE_BARRIER" in RULES
# 10-29 14:3x (EDGE_BARRIER.md part 2): JM_VG1_EB2=1 (default 0 = the
# barrier above unchanged) -> (1) per side the barrier margin is min(E6 margin, painted-line margin) when that side's painted line is seen
# (>= 0.7), vision sees no lane beyond it (lane_<side>_exists < 0.3) and E6 puts the road edge within 1.5 m: "keep the body inside the outer
# painted line" (oc9: catches 33c8976b, which E6 over-reads by 0.6-0.8 m, 4.8 s before its offroad; on the 182 val182 GT-follow (human)
# drives it fires in 6 vs 1 for E6 alone); (2) an armed side is released only after 2 decisions in a row without risk (074e5ee3 in the eb
# smoke: armed / cleared every 0.8 s and went off 5.5 s later than v6esc). Logs the line margins (lL / lR) on every decision.
EB2 = EDGEB and (os.environ.get("JM_VG1_EB2", "0") or "0") == "1"
EB_LINE_SEEN, EB_LINE_NOLANE, EB_LINE_EDGE, EB_REL_N = 0.7, 0.3, 1.5, 2
# 10-29 22:0x (EDGE_BARRIER.md part 9): JM_VG1_EB3=1 (needs EB2; default 0 = EB2 unchanged) -> a CoC
# lane change toward the armed side does not release it while that side's outer painted line is seen with no lane beyond it (the lL / lR
# of the last decision is finite): a lane change needs a lane. 764c8a4a (val182) was released 3x this way at 0.1-0.3 m from the edge.
# Route / plan exceptions unchanged. In the EB2 441 + val182 runs this differs only in 339deecd, 49513907, 764c8a4a.
EB3 = EB2 and (os.environ.get("JM_VG1_EB3", "0") or "0") == "1"
EDGE3_A, EDGE3_TMAX, EDGE3_COOL = 0.5, 2.0, 4.0
if EDGE3:
    if not EDGE_V4: raise RuntimeError("JM_VG1_EDGE3=1 needs JM_VG1_EDGE_V4=1")
    EDGE_M, EDGE_OTHER, EDGE_SHIFT, EDGE_REL = 0.3, 1.0, 0.3, 0.6
EDGE_LC_RE = re.compile(r"lane change|change lanes?|merg|exit|ramp|\bturn", re.I)
EDGE_LC_NOSIDE = re.compile(r"merg|exit|ramp", re.I)
BEND_VMAX = 16.0            # = the guard's TF_VMAX: no turn-follow above it, so no boost past it toward a bend
BEND_TURN = math.radians(45.0)
BEND_SPAN = 60.0
A_BOOST_MAX = 3.0           # hj sastrong max_accel_mps2


def _proj(route, q, heading=None):
    """route projection with the guard's heading gate (station -1 = not covered when the nearest segment points > 90 deg away)"""
    if HGATE and heading is not None:
        return route.project(np.asarray(q, float), heading, HGATE_COS)
    return route.project(np.asarray(q, float))


def _route_bend(route, st):
    """largest heading change of the route within BEND_SPAN m ahead of station st (rad)"""
    i0 = int(np.clip(np.searchsorted(route.cum, st) - 1, 0, len(route.d) - 1)); i1 = int(np.searchsorted(route.cum, st + BEND_SPAN))
    seg = route.d[i0:max(i1, i0 + 1)]; ok = route.seg_len[i0:max(i1, i0 + 1)] > 0.05
    if ok.sum() < 2: return 0.0
    h = np.arctan2(seg[ok, 1], seg[ok, 0]); dh = (h - h[0] + np.pi) % (2 * np.pi) - np.pi
    return float(np.abs(dh).max())


def _log(rec):
    print(json.dumps(rec, separators=(",", ":"), default=lambda o: round(float(o), 3)), flush=True)


class Track:
    """light tracker of one slot at the 0.4 s decision cadence (D397 / D395 'light')"""
    def __init__(self):
        self.on = False; self.c_on = self.c_off = 0; self.miss = 0; self.g = self.c = self.l = math.nan

    def update(self, p, gap, clo, lat, dt):
        if not math.isfinite(p):
            self.__init__(); return None
        self.c_on = self.c_on + 1 if p > 0.6 else 0; self.c_off = self.c_off + 1 if p < 0.4 else 0
        if not self.on and self.c_on >= 1: self.on = True; self.g = self.c = self.l = math.nan
        if self.on and self.c_off >= 2: self.on = False; self.g = self.c = self.l = math.nan
        if self.on and p >= 0.4 and math.isfinite(gap) and math.isfinite(clo):
            if math.isfinite(self.g) and (abs(gap - self.g) > 5.0 or abs(clo - self.c) > 2.0): self.g = self.c = self.l = math.nan
            self.g = gap if not math.isfinite(self.g) else 0.5 * gap + 0.5 * (self.g - self.c * dt)
            self.c = clo if not math.isfinite(self.c) else 0.5 * clo + 0.5 * self.c
            self.l = lat if not math.isfinite(self.l) else 0.5 * lat + 0.5 * self.l; self.miss = 0
        elif self.on and math.isfinite(self.g):
            self.miss += 1; self.g -= self.c * dt
            if self.miss > 1: self.g = self.c = self.l = math.nan
        return (self.g, self.c, self.l) if self.on and math.isfinite(self.g) else None


class Session:
    def __init__(self):
        self.lock = threading.RLock(); self.n = 0; self.tracks = {s: Track() for s in SLOTS}; self.t_last = None
        self.coc = ""; self.v = 0.0; self.v_hist = []; self.qstop_t = -1e18; self.prev_fire = False; self.emerg = False
        self.dec = None; self.raw = None; self.trk = None
        self.lc = None; self.lc_safe_prev = False; self.lc_end_us = -1e18
        self.ours_n = 0; self.ours_side = 0; self.ours_used = False; self.hj_prev = False; self.ep = None    # lane-change trigger episodes
        self.hold_until = -1e18; self.hold_dev_n = 0; self.hold_side = 0
        self.esc_prev = False; self.esc = None
        self.edge_prev = (False, False); self.edge_near = (False, False); self.edge_m = (math.nan, math.nan); self.edge_n = 0
        self.edge_hold = 0; self.edge_relok = 0; self.edge_lane = (False, False); self.edge_lc = None
        self.edge_ema = (math.nan, math.nan); self.edge_t0 = 0; self.edge_cool = (-1e18, -1e18)
        self.eb_ema = (math.nan, math.nan); self.eb_t = None; self.eb_seen = None; self.eb_dref = None; self.eb_run = [0, 0]; self.eb_side = 0; self.eb_n = 0; self.eb_quiet = [0, 0]; self.eb_line = (math.nan, math.nan)


SESS: dict = {}
LOCK = threading.Lock()


def session(sid):
    with LOCK:
        s = SESS.get(sid)
        if s is None:
            s = SESS[sid] = Session()
        return s


def drop(sid):
    with LOCK:
        SESS.pop(sid, None)


def note_speed(sid, v):
    if v is not None and math.isfinite(v):
        s = session(sid)
        with s.lock:
            s.v = float(v)


def clear(sid):
    """a decision tick without a module output: no held decision (the plan as sent); the tracker coasts as on a missed sample"""
    s = SESS.get(sid)
    if s is not None:
        with s.lock:
            s.dec = None; s.prev_fire = False; s.emerg = False


def note_edge(sid, out, now_us):
    """every vision decision, before the route guard runs on this call: the near sides (left, right) from the v1.5 road-edge outputs"""
    if not EDGE_ON:
        return
    s = session(sid)
    with s.lock:
        x = out.get("v15") if out is not None else None
        if x is None or not (math.isfinite(x.get("dist_road_left", math.nan)) and math.isfinite(x.get("dist_road_right", math.nan))):
            s.edge_prev = (False, False); s.edge_m = (math.nan, math.nan)
            if not EDGE_V4: s.edge_near = (False, False)
            _log({"event": "vg1_edge", "sid": sid, "t": int(now_us), "ok": False}); return
        mL, mR = float(x["dist_road_left"]) - EDGE_W2, float(x["dist_road_right"]) - EDGE_W2
        rL, rR = mL, mR
        if EDGEB:
            lL = lR = math.nan
            if EB2:
                ll, eg = (out.get("lane_lines") or {}), (out.get("ego") or {})
                for nm, sg in (("left", 1.0), ("right", -1.0)):
                    d = ll.get(nm) or {}; lat = d.get("lat", math.nan); seen = d.get("seen", 0.0) or 0.0
                    if lat is not None and math.isfinite(lat) and seen >= EB_LINE_SEEN and (eg.get(f"lane_{nm}_exists", 1.0) or 0.0) < EB_LINE_NOLANE:
                        if nm == "left": lL = sg * lat - EDGE_W2
                        else: lR = sg * lat - EDGE_W2
                if math.isfinite(lL) and mL < EB_LINE_EDGE: mL = min(mL, lL)
                if math.isfinite(lR) and mR < EB_LINE_EDGE: mR = min(mR, lR)
                s.eb_line = (lL, lR)
            pL, pR = s.eb_ema
            s.eb_ema = (mL if not math.isfinite(pL) else EB_A * mL + (1 - EB_A) * pL, mR if not math.isfinite(pR) else EB_A * mR + (1 - EB_A) * pR)
            s.eb_t = int(now_us); ego = out.get("ego") or {}
            s.edge_lane = (ego.get("lane_left_exists", 0) > 0.5, ego.get("lane_right_exists", 0) > 0.5)
            rec = {"event": "vg1_edge", "sid": sid, "t": int(now_us), "ok": True, "rL": round(rL, 2), "rR": round(rR, 2),
                   "mL": round(s.eb_ema[0], 2), "mR": round(s.eb_ema[1], 2)}
            if EB2: rec["lL"], rec["lR"] = (round(lL, 2) if math.isfinite(lL) else None), (round(lR, 2) if math.isfinite(lR) else None)
            _log(rec)
            return
        if EDGE3:
            pL, pR = s.edge_ema
            mL = mL if not math.isfinite(pL) else EDGE3_A * mL + (1 - EDGE3_A) * pL
            mR = mR if not math.isfinite(pR) else EDGE3_A * mR + (1 - EDGE3_A) * pR
            s.edge_ema = (mL, mR)
        fL, fR = mL < EDGE_M, mR < EDGE_M
        if EDGE_V4:
            nL, nR = fL and s.edge_prev[0], fR and s.edge_prev[1]; s.edge_prev = (fL, fR); s.edge_m = (mL, mR)
            ego = out.get("ego") or {}
            s.edge_lane = (ego.get("lane_left_exists", 0) > 0.5, ego.get("lane_right_exists", 0) > 0.5)
            if s.edge_hold == 0:
                if EDGE_MINV > 0 and not s.v >= EDGE_MINV: pass          # too slow to start a hold (edge2s)
                elif nL and not nR and mR >= EDGE_OTHER and not (EDGE3 and now_us < s.edge_cool[0]): s.edge_hold, s.edge_relok, s.edge_t0 = 1, 0, now_us
                elif nR and not nL and mL >= EDGE_OTHER and not (EDGE3 and now_us < s.edge_cool[1]): s.edge_hold, s.edge_relok, s.edge_t0 = -1, 0, now_us
            else:
                m = mL if s.edge_hold == 1 else mR
                s.edge_relok = s.edge_relok + 1 if m >= EDGE_REL else 0
                if s.edge_relok >= (1 if EDGE3 else 2): _edge_release(s, now_us)
            s.edge_near = (s.edge_hold == 1, s.edge_hold == -1)
            rec = {"event": "vg1_edge", "sid": sid, "t": int(now_us), "ok": True, "mL": round(mL, 2), "mR": round(mR, 2),
                   "near": [int(s.edge_near[0]), int(s.edge_near[1])], "hold": s.edge_hold, "relok": s.edge_relok, "nudge_side": _nudge_side(s)}
            if EDGE_MINV > 0: rec["v"] = round(s.v, 2)
            if EDGE3: rec["rL"], rec["rR"] = round(rL, 2), round(rR, 2)
            _log(rec)
            return
        s.edge_near = (fL and s.edge_prev[0], fR and s.edge_prev[1]); s.edge_prev = (fL, fR); s.edge_m = (mL, mR)
        _log({"event": "vg1_edge", "sid": sid, "t": int(now_us), "ok": True, "mL": round(mL, 2), "mR": round(mR, 2),
              "near": [int(s.edge_near[0]), int(s.edge_near[1])], "nudge_side": _nudge_side(s)})


def _edge_release(s, now_us):
    """end an edge2 hold; edge3: that side may not enter again for EDGE3_COOL s"""
    if EDGE3 and s.edge_hold != 0:
        c = list(s.edge_cool); c[0 if s.edge_hold == 1 else 1] = now_us + EDGE3_COOL * 1e6; s.edge_cool = tuple(c)
    s.edge_hold, s.edge_relok = 0, 0


def _nudge_side(s):
    """+1 = the left edge is near (move right), -1 = the right edge is near (move left), 0 = none"""
    if "EDGE_NUDGE" not in RULES: return 0
    if EDGE_V4:
        mL, mR = s.edge_m
        if s.edge_hold == 1: return 1 if (math.isnan(mR) or mR >= EDGE_OTHER) else 0
        if s.edge_hold == -1: return -1 if (math.isnan(mL) or mL >= EDGE_OTHER) else 0
        return 0
    (nL, nR), (mL, mR) = s.edge_near, s.edge_m
    if nL and not nR and mR >= EDGE_OTHER: return 1
    if nR and not nL and mL >= EDGE_OTHER: return -1
    return 0


def veto_sides(sid):
    """(left, right): the route guard may not pull toward these sides on this call"""
    if "EDGE_VETO" not in RULES: return (False, False)
    s = SESS.get(sid)
    if s is None: return (False, False)
    with s.lock:
        return s.edge_near


def _route_step_toward(route, car, e):
    """a lateral step >= EDGE_LC_STEP toward side e (+1 left) on the stored route within EDGE_LC_AHEAD m ahead of the car (parallel
    directions before / after, route_lane_correct.steps)"""
    if route is None or car is None: return False
    st, _, _ = _proj(route, car.xy, car.yaw_rad)
    if st < 0 or not route.covers(st): return False
    at = lambda q: np.array([np.interp(q, route.cum, route.p[:, 0]), np.interp(q, route.cum, route.p[:, 1])])
    L = float(route.cum[-1])
    for q in np.arange(st, min(st + EDGE_LC_AHEAD, L - 10.0), 2.0):
        a, b, c, d = at(max(q - 30, 0.0)), at(max(q - 10, 0.0)), at(min(q + 10, L)), at(min(q + 30, L))
        u, w = b - a, d - c
        if np.hypot(*u) < 5 or np.hypot(*w) < 5: continue
        u = u / np.hypot(*u); w = w / np.hypot(*w)
        if float(u @ w) < math.cos(math.radians(15)): continue
        D = float(u[0] * (c - b)[1] - u[1] * (c - b)[0])
        if e * D >= EDGE_LC_STEP: return True
    return False


def _edge_lc(s, side, now_us, times, xy, car, route):
    """V4 lane-change exception: the reason (a / b / c) or None. side = _nudge_side (+1: left edge near)"""
    e = 1 if side == 1 else -1; wd = "left" if e == 1 else "right"; coc = s.coc or ""
    if EDGE_LC_RE.search(coc) and (wd in coc or (EDGE_LC_NOSIDE.search(coc) and "left" not in coc and "right" not in coc)): return "a_coc"
    if _route_step_toward(route, car, e): return "b_route"
    if car is not None:
        tau = (times.astype(np.int64) - now_us) / 1e6; k = int(np.searchsorted(tau, 3.0))
        if k < len(xy):
            c, sn = math.cos(car.yaw_rad), math.sin(car.yaw_rad); d = xy[k] - np.asarray(car.xy, float)
            if e * float(-sn * d[0] + c * d[1]) >= EDGE_LC_PLAN and s.edge_lane[0 if e == 1 else 1]: return "c_plan"
    return None


def _edge_nudge(s, now_us, times, xy, car):
    """sideways delta (N x 2) of the plan away from a near edge, or None"""
    side = _nudge_side(s)
    if side == 0 or car is None: return None
    tau = (times.astype(np.int64) - now_us) / 1e6; w = (tau >= 1.0) & (tau <= 2.0)
    if not w.any(): return None
    c, sn = math.cos(car.yaw_rad), math.sin(car.yaw_rad); d = xy[w] - np.asarray(car.xy, float)
    y12 = float(np.mean(-sn * d[:, 0] + c * d[:, 1]))              # the plan's lateral offset 1-2 s ahead in the car frame (left +)
    if side * y12 < 0.0: return None                                  # already moving away from that edge
    hd = _tangents(xy, car.yaw_rad); nrm = np.column_stack([-np.sin(hd), np.cos(hd)])
    mag = np.where(tau >= 0, -side * EDGE_SHIFT * _mj(np.clip(tau / 1.5, 0.0, 1.0)), 0.0)
    return mag[:, None] * nrm


def note_coc(sid, text):
    if text:
        s = session(sid)
        with s.lock:
            s.coc = str(text).lower()


def _objs(out, s, tracked):
    """leads / followers (gap, speed, lat) from the module output (raw) or the tracker; F0 within 20 m dropped when painted_lead says it is
    not in my painted lane (a line seen and map_lead_in_lane < 0.3)"""
    lanes = out["lanes"]; v = s.v; ll = out.get("lane_lines", {}); pl = out.get("painted_lead", {})
    seen = (ll.get("left", {}).get("seen", 0) >= 0.5) or (ll.get("right", {}).get("seen", 0) >= 0.5)
    leads, folls = [], []
    for sl in ("F0", "R0"):
        d = lanes[sl]
        if tracked:
            t = s.trk.get(sl)
            if t is None: continue
            gap, clo, lat = t
        else:
            if not d["present"] > 0.5 or not math.isfinite(d["gap"]): continue
            gap, clo, lat = d["gap"], d["closing"], d["lat"]
        if sl == "F0" and seen and gap < 20 and pl.get("map_lead_in_lane", 1.0) < 0.3: continue
        if sl == "F0": leads.append((gap, v - clo, lat))
        else: folls.append((gap, v + clo, lat))
    return leads, folls


def _alongside(out, s):
    for sl in ("F1", "R1", "F-1", "R-1"):
        t = s.trk.get(sl); d = out["lanes"][sl]
        if t is None or d.get("oncoming", 0) >= 0.5: continue
        g = t[0] if sl[0] == "F" else -t[0] - LA - 4.7
        if -(4.7 + LA) < g <= 0: return True
    return False


def _rig(points, car):
    c, sn = math.cos(car.yaw_rad), math.sin(car.yaw_rad); d = np.asarray(points, float) - np.array([car.x, car.y])
    return c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]


def _lat_at(xr, yr, x):
    k = np.where(xr > -2.0)[0]
    if len(k) < 2: return math.nan
    xr, yr = xr[k[0]:], yr[k[0]:]; stop = np.where(np.diff(xr) <= 0)[0]
    if len(stop): xr, yr = xr[:stop[0] + 1], yr[:stop[0] + 1]
    if len(xr) < 2 or not (xr[0] <= x <= xr[-1]): return math.nan
    return float(np.interp(x, xr, yr))


def _quad(y0, y10, y20, x):
    return float(np.polyval(np.polyfit([0.0, 10.0, 20.0], [y0, y10, y20], 2), x)) if x <= 20 else float(y20 + (y20 - y10) * (x - 20) / 10.0)


def _lane_frame(out, x):
    ll = out.get("lane_lines", {}); L = ll.get("left", {}); R = ll.get("right", {}); W = ll.get("width", math.nan)
    W = W if math.isfinite(W) and 2.4 < W < 5 else (out["ego"].get("lane_width", 3.5) if 2.4 < out["ego"].get("lane_width", 3.5) < 5 else 3.5)
    Ls, Rs = L.get("seen", 0) >= 0.5, R.get("seen", 0) >= 0.5
    yl = _quad(L["lat"], L["lat_10m"], L["lat_20m"], x) if Ls else math.nan
    yr = _quad(R["lat"], R["lat_10m"], R["lat_20m"], x) if Rs else math.nan
    if Ls and Rs and 2.4 < yl - yr < 5: return (yl + yr) / 2, yl - yr
    if Ls: return yl - W / 2, W
    if Rs: return yr + W / 2, W
    return 0.0, W


def _side_safe(out, s, side, v):
    """LC4 safety (D408) on the raw module outputs, gaps at the 80 % lower bound"""
    ego = out["ego"]; ll = out.get("lane_lines", {})
    lane = (ego.get("lane_left_exists", 0) > 0.5 and ego.get("oncoming_left", 1) < 0.5) or ll.get("left2", {}).get("seen", 0) >= 0.5 if side > 0 \
        else ego.get("lane_right_exists", 0) > 0.5 or ll.get("right2", {}).get("seen", 0) >= 0.5
    if not lane or v > 30.0: return False
    f, b = ("F1", "R1") if side > 0 else ("F-1", "R-1"); F, B = out["lanes"][f], out["lanes"][b]
    if F["present"] > 0.2 and math.isfinite(F["gap"]):
        gf = F["gap"] - 1.61 * F.get("gap_b", 0.0); vs = F["speed"]
        if vs < 1.0 and gf < max(20.0, 3.0 * v): return False
        if vs < v - 1.0 and (gf / max(v - vs, 0.1) < 5.0 or gf < max(10.0, v)): return False
        if gf <= max(6.0, 0.8 * v): return False
        if F["gap"] <= 2.0: return False
    if B["present"] > 0.2 and math.isfinite(B["gap"]):
        gb = B["gap"] - 1.61 * B.get("gap_b", 0.0); cl = B["closing"]
        if gb <= 8.0 or (cl > 0.5 and gb / cl < 4.0) or B["gap"] <= 2.0: return False
    R0 = out["lanes"]["R0"]
    if v > 10.0 and R0["present"] > 0.25 and math.isfinite(R0["gap"]) and R0["gap"] < max(5.0, 0.8 * v): return False
    return True


def decide(sid, out, now_us, car, route, plan_xy, plan_t, tf_on=False):
    """the 0.4 s decision from one module output; car = the guard's latest pose, route = the guard's Polyline (or None), plan = the sent plan
    (poses from now), tf_on = the route guard's turn-follow is on for this session"""
    s = session(sid)
    with s.lock:
        dt = 0.4 if s.t_last is None else max((now_us - s.t_last) / 1e6, 0.05); s.t_last = now_us
        for sl in SLOTS:
            d = out["lanes"][sl]
            s.tracks[sl].update(d["present"], d["gap"], d["closing"], d["lat"], dt)
        s.trk = {}
        for sl in SLOTS:
            t = s.tracks[sl]; s.trk[sl] = (t.g, t.c, t.l) if t.on and math.isfinite(t.g) else None
        v = s.v; s.v_hist.append((now_us, v)); s.v_hist = s.v_hist[-30:]
        rec = {"event": "vg1", "sid": sid, "t": int(now_us), "v": round(v, 2)}
        # plan profile (from the car's position now)
        seg = np.hypot(*np.diff(plan_xy, axis=0).T) if len(plan_xy) > 1 else np.zeros(0); vp = seg / 0.1
        ap = np.diff(np.r_[vp[:1], vp]) / 0.1 if len(vp) else np.zeros(0)
        plan_brakes_3s = bool((ap[:30] < -0.3).any()) if len(ap) else False
        plan_launch_3s = bool((vp[:30] > 1.0).any()) if len(vp) else False
        a_plan = float(np.mean(ap[:5])) if len(ap) >= 5 else 0.0
        e_route = math.nan; bend = 0.0
        if route is not None and car is not None:
            sc, e_route, _ = _proj(route, car.xy, car.yaw_rad)
            if not route.covers(sc): e_route = math.nan
            else: bend = _route_bend(route, sc)
        coc = s.coc; stop_int = bool(STOP_RE.search(coc) or GATE_RE.search(coc))
        dec = None
        if LON:
            leads_raw, _ = _objs(out, s, tracked=False); leads, folls = _objs(out, s, tracked=True)
            L = min(leads, key=lambda x: x[0]) if leads else None; F = min(folls, key=lambda x: x[0]) if folls else None
            if L is not None and L[1] < 1.0 and L[0] < 15: s.qstop_t = now_us
            cand = [x for x in leads_raw if x[0] > 0 and abs(x[2]) < 1.2]                 # EMERGENCY on raw outputs
            Le = min(cand, key=lambda x: x[0]) if cand else None
            ttc = (Le[0] / (v - Le[1])) if (Le is not None and v - Le[1] > 0.5) else 99.0
            fire = Le is not None and Le[0] < 20 and ttc < 1.5; fire2 = fire and s.prev_fire; s.prev_fire = fire
            s.emerg = fire2 or (s.emerg and Le is not None and Le[0] < 20 and ttc < 3.0)
            rec.update(lead=None if L is None else [round(L[0], 1), round(L[1], 1)], foll=None if F is None else [round(F[0], 1), round(F[1], 1)], ttc=round(ttc, 2), coc_stop=stop_int,
                       tf_on=bool(tf_on), bend=round(math.degrees(bend), 1), e=None if not math.isfinite(e_route) else round(e_route, 2))
            esc_dec = None
            if "ESCAPE" in RULES:                                # D417 rear escape: the follower's TTC (raw module output) < 2 s twice, own speed <= 5 m/s
                r0 = out["lanes"]["R0"]; ttc0 = float(r0.get("ttc", math.nan)); ok0 = r0.get("present", 0.0) > 0.5 and math.isfinite(ttc0) and ttc0 > 0
                fire0 = ok0 and ttc0 < ESC_TTC; two0 = fire0 and s.esc_prev; s.esc_prev = fire0
                if s.esc is None and two0 and v <= ESC_VMAX and car is not None:
                    f0 = out["lanes"]["F0"]; stl = out["stop_line"]; room = ESC_ROOM
                    if f0.get("present", 0.0) > 0.5 and math.isfinite(f0.get("gap", math.nan)): room = min(room, max(f0["gap"] - 3.0, 0.0))
                    if stl.get("present", 0.0) > 0.5 and math.isfinite(stl.get("dist", math.nan)): room = min(room, max(stl["dist"] + 1.0, 0.0))
                    s.esc = {"xy": np.array(car.xy, float), "room": float(room), "t": int(now_us)}
                if s.esc is not None and ok0 and ttc0 < ESC_HOLD_TTC and car is not None:
                    left = s.esc["room"] - float(np.hypot(*(np.asarray(car.xy, float) - s.esc["xy"])))
                    if left > 0.3:
                        esc_dec = {"rule": "ESCAPE", "kind": "up", "target": 4.0, "a_up": 2.5, "hold": 16, "start": v < 1.0, "s_cap": float(left)}
                rec["esc"] = None if s.esc is None else {"room": round(s.esc["room"], 1), "ttc": round(ttc0, 2) if math.isfinite(ttc0) else None}
            if s.emerg and "EMERGENCY" in RULES:
                dec = {"rule": "EMERGENCY", "kind": "down", "target": 0.0, "a_dn": 6.0, "hold": 64}
            elif esc_dec is not None:
                dec = esc_dec
            else:
                cap_a = 9.0
                if L is not None and L[0] < 60:
                    g = max(L[0], 0.1); sst = 2.0 + max(0.0, v * 1.0 + v * (v - L[1]) / (2 * math.sqrt(6.0))); cap_a = max(2.0 * (1 - (sst / g) ** 2), -8.0)
                ups = []
                if v < 1.0:
                    if "QUEUE_GO" in RULES and L is not None and L[1] > 1.0 and L[0] < 25 and now_us - s.qstop_t < 3e6:
                        ups.append(("QUEUE_GO", min(L[1] + 1.0, 16.7), 2.0))
                    if "REAR_GO" in RULES and F is not None and F[0] < 15 and F[1] > 1.5 and F[1] - v > 0.5:
                        ups.append(("REAR_GO", min(F[1] + (0.5 if F[0] < 3 else 0.0), 8.0), 2.0))
                elif not stop_int:
                    if "REAR_FLOW" in RULES and F is not None:
                        cl = F[1] - v
                        if F[0] < 30 and cl > 0.5 and F[0] / cl < 4.0:
                            ups.append(("REAR_FLOW", min(v + min(cl, 4.0), 16.7), 2.0))
                    clear = L is None or L[0] >= 40 or L[1] >= v
                    if "BOOST" in RULES and clear and not _alongside(out, s) and (not math.isfinite(e_route) or abs(e_route) <= 1.0) and s.lc is None and not plan_brakes_3s:
                        if v >= 5.0: ab = 2.5 * max(a_plan, 0.0) + 1.0
                        elif plan_launch_3s: ab = max(3.0, 2.5 * max(a_plan, 0.0))
                        else: ab = 0.0
                        ab = min(ab, max(A_BOOST_MAX, a_plan))
                        vmax = BEND_VMAX if bend > BEND_TURN else 20.0
                        if ab > 0 and v < vmax: ups.append(("BOOST", min(vmax, v + 1.6 * ab), ab))
                if ups and cap_a > 0.05 and not tf_on:
                    rule, tgt, a_up = max(ups, key=lambda x: x[1]); a_up = min(a_up, max(cap_a, 0.05))
                    tgt = min(tgt, v + 1.6 * cap_a) if L is not None and L[0] < 60 else tgt
                    if tgt > v + 0.1 or v < 1.0:
                        dec = {"rule": rule, "kind": "up", "target": float(tgt), "a_up": float(a_up), "hold": 16, "start": v < 1.0,
                               "lead": None if L is None else (float(L[0]), float(L[1]))}
        s.dec = dec; s.raw = out
        rec["dec"] = None if dec is None else {k: (round(x, 2) if isinstance(x, float) else x) for k, x in dec.items() if k != "lead"}
        if LC and car is not None and route is not None:
            if tf_on:                                            # the guard's turn-follow owns the lateral: a running change eases out, no new one
                lc = s.lc
                if lc is not None and not lc.get("abort"):
                    lc["abort"] = True; lc["t_abort"] = now_us; lc["f_abort"] = _mj(min((now_us - lc["t0"]) / 1e6 / lc["T"], 1.0)); rec["lc"] = {"state": "tf_abort"}
                elif lc is not None and (now_us - lc["t_abort"]) / 1e6 >= lc["T"]:
                    s.lc = None; s.lc_end_us = now_us; rec["lc"] = {"state": "aborted"}
                s.ours_n = 0; s.ours_used = False; s.hj_prev = False; s.ep = None; s.lc_safe_prev = False; s.hold_until = min(s.hold_until, now_us)
            else:
                rec["lc"] = _lc_decide(s, out, now_us, car, route, plan_xy, v, e_route)
                if not LC_APPLY and s.lc is not None:            # shadow: log the start, drop it (no running change, no hold)
                    s.lc = None; s.lc_end_us = now_us; rec["lc"]["shadow"] = True
        _log(rec)
        return dec


def _lc_decide(s, out, now_us, car, route, plan_xy, v, e_route):
    if s.lc is not None and (now_us - s.lc["t0"]) / 1e6 > s.lc["T"] + 4.0:          # a lane change ends at the latest T + 4 s after its start
        s.lc = None; s.lc_end_us = now_us; s.hold_until = now_us + 4e6; s.hold_side = 0; s.hold_dev_n = 0
        return {"state": "done", "by": "time"}
    if not math.isfinite(e_route):                              # the route does not cover the car: no trigger (a running change keeps going)
        s.ours_n = 0; s.ours_used = False; s.hj_prev = False; s.ep = None; s.lc_safe_prev = False
        return None if s.lc is None else {"state": "running", "route": False}
    st, _, _ = _proj(route, car.xy, car.yaw_rad); ahead = route.p[route.cum >= st - 5.0]
    if len(ahead) < 2: return None
    rx, ry = _rig(ahead, car); r = {x: _lat_at(rx, ry, X0 + x) for x in (10, 20, 30, 40)}
    px, py = _rig(plan_xy, car); p10 = _lat_at(px, py, X0 + 10)
    stop = out["stop_line"]; stop_near = stop.get("present", 0) > 0.5 and stop.get("dist", 99.0) < 30.0
    if s.lc is not None:                                         # running: re-check safety, abort before half way
        lc = s.lc; frac = min((now_us - lc["t0"]) / 1e6 / lc["T"], 1.0)        # time share of the blend (= its sideways share at 0.5)
        safe = _side_safe(out, s, lc["side"], v)
        if (abs(e_route) < 0.5 and frac >= 1.0) or (now_us - lc["t0"]) / 1e6 > lc["T"] + 4.0:
            s.lc = None; s.lc_end_us = now_us; s.hold_until = now_us + 4e6; s.hold_side = 0; s.hold_dev_n = 0
            return {"state": "done"}
        if not safe and frac < 0.5 and not lc.get("abort"):
            lc["abort"] = True; lc["t_abort"] = now_us; lc["f_abort"] = _mj(frac)        # the sideways share reached, eased back to 0 over T
            return {"state": "abort", "frac": round(frac, 2)}
        if lc.get("abort") and (now_us - lc["t_abort"]) / 1e6 >= lc["T"]:
            s.lc = None; s.lc_end_us = now_us
            return {"state": "aborted"}
        return {"state": "running", "frac": round(frac, 2), "safe": safe}
    if now_us - s.lc_end_us < 3e6: return {"state": "cool"}
    # triggers as the LC4 counterfactual (lane_change_analyze.triggers, lane_change_combo.hj_triggers): ours = the route 20 and 30 m ahead in
    # the next lane for >= 3 decisions (one episode per run); hj = the car >= 1.5 m off the route with the plan not coming back (episode
    # start when it begins); then two safe decisions in a row within 3 s of the episode start
    ours = None
    if math.isfinite(r[20]) and math.isfinite(r[30]):
        c20, w20 = _lane_frame(out, 20); c30, w30 = _lane_frame(out, 30); o20, o30 = r[20] - c20, r[30] - c30
        if 0.65 * w20 <= abs(o20) <= 1.5 * w20 and 0.65 * w30 <= abs(o30) <= 1.5 * w30 and np.sign(o20) == np.sign(o30):
            ours = int(np.sign(o20))
    s.ours_n = s.ours_n + 1 if (ours is not None and ours == s.ours_side) else (1 if ours is not None else 0)
    s.ours_side = ours if ours is not None else 0
    if ours is None: s.ours_used = False
    hj = None
    if abs(e_route) >= 1.5 and math.isfinite(p10) and math.isfinite(r[10]):
        p_off = p10 - r[10]                                       # the plan's offset from the route at 10 m (left +); e_route: the car's (left +)
        if np.sign(p_off) == np.sign(e_route) and abs(p_off) >= abs(e_route) - 0.3: hj = -int(np.sign(e_route))
    hj_start = hj is not None and not s.hj_prev; s.hj_prev = hj is not None
    if s.ep is None:
        if hj_start: s.ep = {"t": now_us, "side": hj, "src": "hj"}
        elif ours is not None and s.ours_n >= 3 and not s.ours_used: s.ep = {"t": now_us, "side": ours, "src": "ours"}; s.ours_used = True
        if s.ep is not None: s.lc_safe_prev = False
    if s.ep is None:
        return {"state": "trigger", "n": s.ours_n, "side": ours} if ours is not None else None
    if now_us - s.ep["t"] > 3.05e6:
        src = s.ep["src"]; s.ep = None; s.lc_safe_prev = False
        return {"state": "timeout", "src": src}
    side = s.ep["side"]; _, w_now = _lane_frame(out, 0.0)
    if abs(e_route) > 1.5 * w_now:                              # farther than the next lane: not a lane change (another road / branch)
        s.lc_safe_prev = False; return {"state": "too_far", "d": round(abs(e_route), 2)}
    rt = [r[x] for x in (10, 20, 30, 40)]
    parallel = all(math.isfinite(x) for x in rt) and max(abs(b - a) for a, b in zip(rt, rt[1:])) <= 0.4
    ll = out.get("lane_lines", {}); line = (ll.get("left", {}) if side > 0 else ll.get("right", {})).get("seen", 0) >= 0.5
    safe = parallel and line and not stop_near and _side_safe(out, s, side, v)
    go = safe and s.lc_safe_prev; s.lc_safe_prev = safe
    if not go: return {"state": "wait", "src": s.ep["src"], "parallel": parallel, "line": line, "stop_near": stop_near, "safe": safe}
    d = abs(e_route); T = float(np.clip(max(math.sqrt(5.77 * max(d, 0.1) / 3.0), 0.12 * v), 1.5, 3.5))
    s.lc = {"t0": now_us, "T": T, "side": side, "e0": e_route, "src": s.ep["src"]}; s.ep = None; s.lc_safe_prev = False
    return {"state": "start", "side": side, "src": s.lc["src"], "T": round(T, 2), "d": round(d, 2)}


def _mj(u):
    """minimum-jerk share 0 -> 1 over u in [0, 1]"""
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


def _tangents(xy, yaw0):
    """tangent heading per pose (central differences over steps >= 5 cm, else the previous one / yaw0)"""
    h = np.empty(len(xy)); last = yaw0 if yaw0 is not None else 0.0
    for i in range(len(xy)):
        a, b = max(i - 1, 0), min(i + 1, len(xy) - 1); d = xy[b] - xy[a]
        if math.hypot(*d) >= 0.05: last = math.atan2(d[1], d[0])
        h[i] = last
    return h


def _lateral(s, route, now_us, times, xy, car_yaw=None):
    """sideways delta (N x 2) of the plan toward the route for a running lane change (blend share grows with time) or a hold pull.
    One reference offset of the plan from the route (heading-gated projections): for a lane change the median over the plan 10-40 m ahead
    (where the start checked the route is parallel), for a hold the median over 1.2-2.0 s ahead; the plan is moved by it along its own normal
    with the min-jerk share, so a jagged or broken route farther ahead does not bend the plan and the plan's timing is unchanged."""
    lc = s.lc
    if lc is None and now_us >= s.hold_until: return None
    hd = _tangents(xy, car_yaw); tau = (times.astype(np.int64) - now_us) / 1e6; n = len(xy)
    k0 = int(np.searchsorted(tau, 0.0)) if (tau >= 0).any() else n
    if k0 >= n - 1: return None
    sa = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]; ahead = sa - sa[k0]
    win = ((ahead >= 10.0) & (ahead <= 40.0)) if lc is not None else ((tau >= 1.2) & (tau <= 2.0))
    win[:k0] = False
    d = []
    for i in np.where(win)[0]:
        st, di, _ = _proj(route, xy[i], hd[i])
        if route.covers(st): d.append(di)
    if not d:                                                    # nothing covered in the window: the first covered point from now
        for i in range(k0, n):
            st, di, _ = _proj(route, xy[i], hd[i])
            if route.covers(st): d.append(di); break
    if not d: return None
    dref = float(np.median(d)); nrm = np.column_stack([-np.sin(hd), np.cos(hd)])
    if lc is not None:
        if lc.get("abort"):
            f = lc["f_abort"] * (1.0 - _mj(np.clip(((now_us - lc["t_abort"]) / 1e6 + tau) / lc["T"], 0.0, 1.0)))
        else:
            f = _mj(np.clip(((now_us - lc["t0"]) / 1e6 + tau) / lc["T"], 0.0, 1.0))
        mag = -dref * f
    else:                                                        # guard-style hold: only pull a drift beyond 1 m back, at most 1 m
        mag = -math.copysign(min(max(abs(dref) - 1.0, 0.0), 1.0), dref) * _mj(np.clip(tau / 1.5, 0.0, 1.0))
    mag = np.where(tau >= 0, mag, 0.0)
    return mag[:, None] * nrm


def _eb_shift(s, sid, now_us, times, xy, car, route, tf_on):
    """EDGE_BARRIER: the sideways delta (N x 2) of the plan away from an armed near road edge, or None"""
    if not EDGEB: return None
    def off(why=None):
        if s.eb_side != 0 and why: _log({"event": "vg1_eb_off", "sid": sid, "t": int(now_us), "side": s.eb_side, "why": why})
        s.eb_side = 0; s.eb_run = [0, 0]; return None
    if s.eb_t is None or now_us - s.eb_t > EB_STALE: return off("stale")
    if car is None or route is None or tf_on: return off("tf_on" if tf_on else None)
    st, dc, _ = _proj(route, car.xy, car.yaw_rad)
    if st < 0 or not route.covers(st): return off("route")
    dec = s.eb_t == now_us and s.eb_seen != now_us
    if dec: s.eb_seen = now_us; s.eb_dref = dc
    if s.eb_dref is None: return None
    tau = (times.astype(np.int64) - now_us) / 1e6; w = np.where((tau >= 1.0 - 1e-6) & (tau <= 2.0 + 1e-6))[0]
    if not len(w): return None
    hd = _tangents(xy, car.yaw_rad); dp = []
    for i in w:
        sti, di, _ = _proj(route, xy[i], hd[i])
        if sti >= 0 and route.covers(sti): dp.append(di)
    if not dp: return None
    dp = np.asarray(dp, float); mh = [math.nan, math.nan]
    for side, si in ((1, 0), (-1, 1)):
        m, mo = s.eb_ema[si], s.eb_ema[1 - si]
        if not (math.isfinite(m) and math.isfinite(mo)): continue
        mh[si] = m - side * (dc - s.eb_dref) - float(np.max(side * (dp - dc)))
        if dec:
            risk = mh[si] < EB_BUF and m < EB_NEAR and mo >= EB_OTHER and s.v >= EB_VMIN and side * dc >= -EB_IN
            s.eb_run[si] = s.eb_run[si] + 1 if risk else 0
            s.eb_quiet[si] = 0 if risk else s.eb_quiet[si] + 1
    if dec:
        armed = [side for side, si in ((1, 0), (-1, 1)) if s.eb_run[si] >= 2]
        new = armed[0] if len(armed) == 1 else 0
        if EB2 and s.eb_side != 0 and s.eb_quiet[0 if s.eb_side == 1 else 1] < EB_REL_N: new = s.eb_side       # EB2: release after 2 quiet decisions
        if new != s.eb_side:
            if new: _log({"event": "vg1_eb_on", "sid": sid, "t": int(now_us), "side": new, "mL": round(s.eb_ema[0], 2), "mR": round(s.eb_ema[1], 2),
                          "mhat": round(mh[0 if new == 1 else 1], 2), "dc": round(dc, 2), "v": round(s.v, 2)})
            elif s.eb_side: _log({"event": "vg1_eb_off", "sid": sid, "t": int(now_us), "side": s.eb_side, "why": "clear"})
            s.eb_side = new
    side = s.eb_side
    if side == 0: return None
    si = 0 if side == 1 else 1
    if s.v < EB_VMIN or side * dc < -EB_IN: return off("gate")
    why = _edge_lc(s, side, now_us, times, xy, car, route)
    if why is not None:
        if not (EB3 and why == "a_coc" and math.isfinite(s.eb_line[si])): return off("lc_" + why)
        if dec: _log({"event": "vg1_eb_keep", "sid": sid, "t": int(now_us), "side": side, "why": why, "line": round(s.eb_line[si], 2)})
    delta = min(EB_CAP, EB_BUF - mh[si]) if math.isfinite(mh[si]) else 0.0
    if delta <= 0.0: return None
    s.eb_n += 1
    if s.eb_n % 4 == 1: _log({"event": "vg1_eb", "sid": sid, "t": int(now_us), "side": side, "delta": round(delta, 3), "mhat": round(mh[si], 2), "n": s.eb_n})
    nrm = np.column_stack([-np.sin(hd), np.cos(hd)])
    mag = np.where(tau >= 0, -side * delta * _mj(np.clip(tau / EB_RAMP, 0.0, 1.0)), 0.0)
    return mag[:, None] * nrm


def apply(sid, response, now_us, car, route, start_path_fn=None, tf_on=False):
    """every Drive call: the held decision on the sent plan. Returns the response to send (a modified copy) or the response unchanged.
    tf_on: the route guard's turn-follow is on now -> no lateral change and no speed-up from VG1 (emergency braking stays)"""
    s = SESS.get(sid)
    if s is None: return response
    with s.lock:
        dec, lc_on, hold = s.dec, LC_APPLY and s.lc is not None, LC_APPLY and now_us < s.hold_until
        if EDGE3 and s.edge_hold != 0 and now_us - s.edge_t0 >= EDGE3_TMAX * 1e6:
            _log({"event": "vg1_edge_tmax", "sid": sid, "t": int(now_us), "side": s.edge_hold})
            _edge_release(s, now_us); s.edge_near = (False, False)
        nudge = _nudge_side(s) != 0 and not tf_on
        if nudge and EDGE_V4 and len(response.trajectory.poses) >= 3:
            _pt = np.array([int(p.timestamp_us) for p in response.trajectory.poses], dtype=np.int64)
            _px = np.array([(p.pose.vec.x, p.pose.vec.y) for p in response.trajectory.poses], dtype=np.float64)
            why = _edge_lc(s, _nudge_side(s), now_us, _pt, _px, car, route)
            if why is not None:
                _log({"event": "vg1_edge_lc", "sid": sid, "t": int(now_us), "side": s.edge_hold, "why": why})
                _edge_release(s, now_us); s.edge_near = (False, False); nudge = False
        eb_d = None
        if EDGEB and len(response.trajectory.poses) >= 3:
            _bt = np.array([int(p.timestamp_us) for p in response.trajectory.poses], dtype=np.int64)
            _bx = np.array([(p.pose.vec.x, p.pose.vec.y) for p in response.trajectory.poses], dtype=np.float64)
            eb_d = _eb_shift(s, sid, now_us, _bt, _bx, car, route, tf_on)
        if dec is None and not lc_on and not hold and not nudge and eb_d is None: return response
        poses = response.trajectory.poses
        if len(poses) < 3: return response
        times = np.array([int(p.timestamp_us) for p in poses], dtype=np.int64); xy = np.array([(p.pose.vec.x, p.pose.vec.y) for p in poses], dtype=np.float64)
        i0 = int(np.searchsorted(times, now_us))
        if i0 >= len(poses) - 3: return response
        new = xy.copy(); info = {}
        if (lc_on or hold) and route is not None and (not tf_on or (lc_on and s.lc.get("abort"))):
            dl = _lateral(s, route, now_us, times, xy, None if car is None else car.yaw_rad)
            if dl is not None:
                if hold and not lc_on:                           # the model's choice wins: two fresh plans in a row drifting the same way + safe side
                    k16 = min(i0 + 16, len(xy) - 1); st16, d16, _ = _proj(route, xy[k16], _tangents(xy, None if car is None else car.yaw_rad)[k16])
                    if abs(d16) > 1.0 and s.raw is not None and _side_safe(s.raw, s, int(np.sign(d16)), s.v):     # the plan keeps drifting to a safe side
                        s.hold_dev_n += 1
                        if s.hold_dev_n >= 32: s.hold_until = now_us; dl = None
                    else:
                        s.hold_dev_n = 0
                if dl is not None:
                    new = new + dl; info["lat_max"] = round(float(np.hypot(*dl.T).max()), 2)
        if eb_d is not None:
            new = new + eb_d; info["eb"] = s.eb_side
        if nudge:
            dn = _edge_nudge(s, now_us, times, xy, car)
            if dn is not None:
                new = new + dn; info["edge"] = _nudge_side(s); s.edge_n += 1
                if s.edge_n % 4 == 1: _log({"event": "vg1_edge_nudge", "sid": sid, "t": int(now_us), "side": info["edge"], "n": s.edge_n})
        if dec is not None and LON and not (tf_on and dec["kind"] == "up"):
            plan = new[i0:]; v0 = s.v
            sp = start_path_fn() if (dec.get("start") and start_path_fn is not None) else None
            rpath = None
            if route is not None and car is not None:
                st, _, _ = _proj(route, car.xy, car.yaw_rad)
                if route.covers(st): rpath = route.p[route.cum >= st]
            if dec["kind"] == "down":
                res = RT.retime(plan, v0, dec["target"], hold=dec["hold"], a_dn_target=dec["a_dn"], kind="down", route=rpath)
            else:
                res = RT.retime(plan, v0, dec["target"], hold=dec["hold"], a_up=dec["a_up"], route=rpath, start_path=sp, lead=dec.get("lead"), kind="up",
                               s_cap=dec.get("s_cap"))
            pts = res[0]
            if pts is not None:
                new = np.vstack([new[:i0], pts[:len(plan)]]); info.update(rule=dec["rule"], extra_1p6=res[2]["extra_1p6"], held=res[2]["held_at_plan_stop"])
        if np.max(np.abs(new - xy)) < 1e-3: return response
        out = type(response)(); out.CopyFrom(response)
        from route_nav.route_guard import _heading_turn, _rotate_z
        turn = _heading_turn(xy, new)
        for i in range(len(new)):                                # standing poses moved onto a path (a start): yaw from the new path itself
            a, b = max(i - 1, 0), min(i + 1, len(new) - 1)
            if turn[i] == 0.0 and math.hypot(*(xy[b] - xy[a])) < 0.05 and math.hypot(*(new[b] - new[a])) >= 0.05:
                q = out.trajectory.poses[i].pose.quat; yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                dh = math.atan2(new[b][1] - new[a][1], new[b][0] - new[a][0]) - yaw; turn[i] = math.atan2(math.sin(dh), math.cos(dh))
        for pose, (x, y), tr in zip(out.trajectory.poses, new, turn):
            pose.pose.vec.x = float(x); pose.pose.vec.y = float(y)
            if tr != 0.0: _rotate_z(pose.pose.quat, tr)
        if s.n % 4 == 0: _log({"event": "vg1_apply", "sid": sid, "t": int(now_us), **info})
        s.n += 1
        return out

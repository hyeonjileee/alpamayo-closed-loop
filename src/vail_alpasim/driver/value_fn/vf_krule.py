"""Speed-k rule layer for the value function (D369 addenda 4-5: <SRV>-75's v3c). Candidates are Q3's own plan x k 0.95 / 1 / 1.05; per decision the rule layer says
which k the learned selector (KHx, Pareto, margin) may pick and when a k is forced. Offline reference: <SRV>-75's holdout_k_v3b_fix.py
rules(zone, sf_c) (b2 holdout: -1.22 +- 0.49 / -1.21 +- 0.49 x 1e-3 per decision vs Q3, seed sets 0-2 / 100-102).
Head outputs per group (heads_rt order, 7 + missing flag): [0] near logit, [1] time-to-contact logit, [4] approaching logit (trained only
with a car within 30 m, so it is used together with the gap), [5] gap / 10 m. A group is present when its flag is 0 and its outputs are
finite; an absent group makes its head states false.
  f_danger = front TTC p > 0.5            f_appr = f_danger or (front gap < 30 m and approaching p > 0.5)
  f_near   = front near p > 0.5           r_danger = rear TTC p > 0.5            free = front present and front gap >= 55 m
  heading  = |direction change of Q3's plan (k 1, guarded) between 2.0 and 3.2 s|
  zone     = speed >= 10 m/s and (nav "Turn left/right in Nm" with N <= 40 or heading > 0.2 rad)
Rules, first match:
  1 r_danger  no 0.95; 1.05 forced unless f_danger or zone (then k 1)
  2 zone      0.95 forced
  3 f_appr    no 1.05 (learned 0.95 / 1)
  4 f_near    k 1
  5 safe      no 0.95; 1.05 forced when heading < 0.05, free and speed < 10 m/s, else learned 1 / 1.05
The learned pick runs only when every head group is present (offline, the first 2.4 s had no head outputs and kept Q3's k).
v3d (<SRV>-75's holdout_k_v3d.py rules(zone, sf_c, True)): v3c + rule 3 also blocks 0.95 (so k 1) while the rear
head sees a near follower (r_near = rear near p > 0.5, < 15 m); b2 -1.22 / -1.20 vs v3c -1.22 / -1.21, fires in 6.2 % of decisions."""
import math
import re

import numpy as np

NAV_TURN_RX = re.compile(r"Turn (left|right) in (\d+)m")
NH = 7


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(x)))


def v3c(Hv, groups, speed: float, nav_text: str, gd, geo, rear_near_block: bool = False) -> dict:
    """Hv: head outputs (7 + missing flag per group, in `groups` order); speed: ego speed (m/s, the gate entry 'speed'); nav_text: the
    route prompt's navigation text; gd: Q3's candidate (k 1, guarded) at `geo` (vf_features.GEO) in the t0 rig frame
    rear_near_block: v3d's extra block (rule 3 with a near follower -> no 0.95 either)
    -> {rule 1-5, blocked: k values the learned pick may not take, forced: k or None, learn: whether the learned pick runs, + states}"""
    Hv = np.asarray(Hv, np.float64); present = {}
    for gi, g in enumerate(groups):
        o = gi * (NH + 1); present[g] = bool(Hv[o + NH] == 0 and np.all(np.isfinite(Hv[o:o + NH])))
    fo, ro = groups.index("front") * (NH + 1), groups.index("rear") * (NH + 1); f_ok, r_ok = present["front"], present["rear"]
    gap = 10.0 * float(Hv[fo + 5]) if f_ok else None
    f_danger = f_ok and _sig(Hv[fo + 1]) > 0.5
    f_appr = f_danger or (f_ok and gap < 30.0 and _sig(Hv[fo + 4]) > 0.5)
    f_near = f_ok and _sig(Hv[fo + 0]) > 0.5
    r_danger = r_ok and _sig(Hv[ro + 1]) > 0.5
    r_near = r_ok and _sig(Hv[ro + 0]) > 0.5; rear_gap = 10.0 * float(Hv[ro + 5]) if r_ok else None
    m = NAV_TURN_RX.match(nav_text or ""); nav_m = float(m.group(2)) if m else None
    g = np.asarray(gd, np.float64); i2, i3 = list(geo).index(20), list(geo).index(32)
    heading = abs(math.atan2(g[i3, 1] - g[i2, 1], g[i3, 0] - g[i2, 0]))
    zone = speed >= 10.0 and ((nav_m is not None and nav_m <= 40.0) or heading > 0.2)
    free = f_ok and gap >= 55.0
    if r_danger:
        rule, blocked, forced = 1, [0.95, 1.05] if (f_danger or zone) else [0.95], None if (f_danger or zone) else 1.05
    elif zone:
        rule, blocked, forced = 2, [1.05], 0.95
    elif f_appr:
        rule, blocked, forced = 3, ([0.95, 1.05] if (rear_near_block and r_near) else [1.05]), None
    elif f_near:
        rule, blocked, forced = 4, [0.95, 1.05], None
    else:
        fast = heading < 0.05 and free and speed < 10.0
        rule, blocked, forced = 5, [0.95], 1.05 if fast else None
    return {"rule": rule, "blocked": blocked, "forced": forced, "learn": all(present.values()), "f_danger": bool(f_danger), "f_appr": bool(f_appr),
            "f_near": bool(f_near), "r_danger": bool(r_danger), "r_near": bool(r_near), "zone": bool(zone), "free": bool(free), "speed": round(float(speed), 2),
            "nav_m": nav_m, "heading": round(heading, 4), "gap": None if gap is None else round(gap, 1), "rear_gap": None if rear_gap is None else round(rear_gap, 1), "set": "v3d" if rear_near_block else "v3c"}


def v3d(Hv, groups, speed: float, nav_text: str, gd, geo) -> dict:
    """v3c + no learned 0.95 in rule 3 while the rear head sees a near follower"""
    return v3c(Hv, groups, speed, nav_text, gd, geo, rear_near_block=True)

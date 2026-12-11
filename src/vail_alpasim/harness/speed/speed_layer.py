"""Speed layer 'fv2' (D369 20:3x: flow + start from the departure head v2; <SRV>-75's offline spec =
cf_exact.run(fixmode=True, use=("START", "FLOW")) with cf_heads6.head_fn, development counterfactual: 6 of 35 rear-end endings helped, 0 new
collisions in passing scenes, 11 % of scenes touched). At every fresh plan, from that decision's head outputs only (the plan carries the
decision until the next one):
  rear danger = rear TTC<6 p > 0.8, follower closing = 3 x rear[6]; front gap = 10 x front[5], lead speed = ego - 3 x front[6] (the departure
  head's speed estimate when it says the lead has started), front near = front[0] p > 0.5; beside = side_left / side_right [1] p > 0.5;
  lead started = departure head v2 (front_depart.pt) p > 0.9 (lead within 40 m moving > 1 m/s).
  blocked (no change) when the CoC names pedestrian / crosswalk / yield / stop sign / stop-controlled / nudge / cyclist / bicycle / red /
  yellow as a word (10-25 20:5x: word boundaries, a plural s / es allowed - 'red' no longer matches cleared / reduce /
  covered / entered, 'pedestrians' / 'cyclists' still match; 21:1x fv2c: 'traffic light' dropped - 52 % of
  the CoCs naming one say it is green, i.e. go - and 'yellow' added, so only a stop intent blocks), a car is beside, or the rear / front head
  has no frames.
  FLOW   ego >= 2 m/s, rear danger, not decelerating (ego speed 1 s ago - now <= 0.5 m/s), no lead within 40 m slower than us:
         target = ego + max(closing, 0), at most ego + 4 m/s
  START  ego < 2 m/s and the lead has started (a follower alone never starts us): target = the lead speed estimate
  apply  as cf_exact.run(fixmode) tick by tick on the plan: the plan keeps its path; for the 1.6 s until the next decision the target holds
         (at least the plan's speed), then the plan's own speed; the speed moves toward it at <= 2 m/s^2 up and <= 3 m/s^2 down; while ahead of
         the plan and a lead is seen (front near or gap < 55 m) the decision's head gap minus our lead over the plan must keep 2 m + 0.5 s x v
         (else the speed drops toward the lead speed, also below the plan); a standing plan (< 2 m in 3.2 s) starts along the given path (the
         guard's route or the last moving plan), else no start."""
import math
import re

import numpy as np

GATE = ("pedestrian", "crosswalk", "yield", "stop sign", "stop-controlled", "nudge", "cyclist", "bicycle", "red", "yellow")
GATE_RX = re.compile(r"\b(" + "|".join(re.escape(w) for w in GATE) + r")(?:s|es)?\b", re.I)
NH = 7
DT = 0.1
HOLD = 16                   # steps of 0.1 s the decision's target holds (the next fresh plan comes ~1.6 s later)


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(x)))


def decide(Hv, groups, dep, v_ego: float, v_1s: float, coc: str) -> dict:
    """Hv: head outputs (7 + missing flag per group, `groups` order); dep: departure head outputs (logit, speed / 3, gap / 10) or None;
    v_ego: ego speed now (m/s); v_1s: ego speed 1 s ago; coc: the CoC text -> {mode: FLOW / START / None, target, why, head values}"""
    Hv = np.asarray(Hv, np.float64)
    def present(g):
        o = groups.index(g) * (NH + 1); return bool(Hv[o + NH] == 0 and np.all(np.isfinite(Hv[o:o + NH])))
    ro, fo = groups.index("rear") * (NH + 1), groups.index("front") * (NH + 1)
    out = {"mode": None, "target": None, "v": round(float(v_ego), 2)}
    if not (present("rear") and present("front")):
        out["why"] = "heads missing"; return out
    rp, rclose = _sig(Hv[ro + 1]), 3.0 * float(Hv[ro + 6]); fgap, fnear = 10.0 * float(Hv[fo + 5]), _sig(Hv[fo + 0]) > 0.5
    lspeed = float(v_ego) - 3.0 * float(Hv[fo + 6]); beside = False
    for g in ("side_left", "side_right"):
        if g in groups and present(g): beside = beside or _sig(Hv[groups.index(g) * (NH + 1) + 1]) > 0.5
    p_dep = speed_hat = None; started = False
    if dep is not None and np.all(np.isfinite(dep)):
        p_dep, speed_hat = _sig(dep[0]), 3.0 * float(dep[1]); started = p_dep > 0.9
        if started: lspeed = speed_hat
    out.update(p_rear=round(rp, 3), rclose=round(rclose, 2), fgap=round(fgap, 1), lspeed=round(lspeed, 2), fnear=bool(fnear), beside=bool(beside),
               p_dep=None if p_dep is None else round(p_dep, 3), speed_hat=None if speed_hat is None else round(speed_hat, 2),
               lead_seen=bool(fnear or fgap < 55.0))
    m = GATE_RX.search(coc or "")
    if m is not None:
        out["why"] = f"coc: {m.group(1).lower()}"; return out
    if beside:
        out["why"] = "beside"; return out
    if v_ego < 2.0:
        if started:
            out.update(mode="START", target=round(lspeed, 2), why="lead started")
        else:
            out["why"] = "stopped, lead not started"
        return out
    decel = v_ego < v_1s - 0.5
    if rp > 0.8 and not decel and not (fgap < 40.0 and lspeed < v_ego):
        out.update(mode="FLOW", target=round(min(v_ego + max(rclose, 0.0), v_ego + 4.0), 2), why="rear danger")
    else:
        out["why"] = "no rear danger" if rp <= 0.8 else ("decelerating" if decel else "slower lead within 40 m")
    return out


def _along(path: np.ndarray, s: np.ndarray) -> np.ndarray:
    """points at arc lengths s along a polyline (straight on past its end)"""
    seg = np.hypot(*np.diff(path, axis=0).T); cum = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-6]); path, cum = path[keep], cum[keep]
    if len(path) < 2:
        return np.repeat(path[:1], len(s), 0)
    pts = np.column_stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])])
    over = s > cum[-1]
    if over.any():
        d = path[-1] - path[-2]; d = d / max(np.hypot(*d), 1e-9); pts[over] = path[-1] + (s[over] - cum[-1])[:, None] * d
    return pts


def retime_plan(xy: np.ndarray, d: dict, alt_path=None, acc: float = 2.0):
    """xy: the plan's 65 poses (world or rig, 0.1 s apart, [0] = the car now); d: decide() output with a mode; alt_path: a path (N x 2, from
    the car) for a standing plan -> (new 65 poses, info) or (None, info) when nothing changes / no path to start on"""
    xy = np.asarray(xy, np.float64); n = len(xy); seg = np.hypot(*np.diff(xy, axis=0).T); S_plan = np.concatenate([[0.0], np.cumsum(seg)])
    path = xy
    if d["mode"] == "START" and S_plan[min(32, n - 1)] < 2.0:            # a standing plan has no path to speed up along
        if alt_path is None or len(alt_path) < 2:
            return None, {"applied": False, "why": "standing plan, no route / last moving plan"}
        path = np.vstack([xy[:1], np.asarray(alt_path, np.float64)]); S_plan = np.zeros(n)
    v0, V = float(d["v"]), float(d["target"]); lead = d.get("lead_seen", False); fgap = float(d.get("fgap", 99.0)); ls = float(d.get("lspeed", 0.0))
    S = np.zeros(n); v = v0
    for i in range(1, n):
        vp = (S_plan[i] - S_plan[i - 1]) / DT; ds = S[i - 1] - S_plan[i - 1]
        tgt = max(V, vp) if i <= HOLD else vp
        if ds <= 0.05:
            tgt = max(tgt, vp)
        elif lead:
            g_ = fgap - ds; want = 2.0 + 0.5 * v
            if g_ < want:
                tgt = min(tgt, max(ls - (want - g_), 0.0))
        v = min(tgt, v + acc * DT) if tgt > v else max(tgt, v - 3.0 * DT)
        S[i] = S[i - 1] + v * DT
    extra = S - S_plan
    if extra.max() < 0.05:
        return None, {"applied": False, "why": "no advance beyond the plan"}
    new = _along(path, S); new[0] = xy[0]
    return new, {"applied": True, "extra_1p6": round(float(extra[16]), 2), "extra_3p2": round(float(extra[min(32, n - 1)]), 2),
                 "v_max": round(float(np.max(np.diff(S)) / DT), 2), "start_path": d["mode"] == "START" and path is not xy}

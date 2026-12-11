"""Gate v1 inputs, computed the same way offline (qsel_label.py / fitting) and in the driver (entrypoint_gate.py).
Pure numpy so the driver image and the analysis venv both run it unchanged.

Inputs per inference (all available inside the driver before any plan is executed):
  history_xyz  (16, 3) ego positions at 0.1 s ending at t0, t0 frame   -> speed, accel
  nav_text, coc_text, ppl                                            -> route flags, CoC intent classes, log ppl
  v_coc0, v_prompt0, v_coc5, v_prompt5  (64, 2) velocity branches at flow step 0 (x0) and step 5 (after 5 Euler steps at w=1)
  plans  {pair: (64, 3)} candidate plans in the t0 frame, pair = (w1, w2) as floats; must include DEFAULT

Stage 1 target (offline only): the DEFAULT plan's signed longitudinal error vs the human at 3 s (+ = ahead).
Stage 2 (shared, `choose`): among CANDIDATES pick the plan whose lon offset vs the default at 3 s best cancels the prediction.
"""
from __future__ import annotations
import re
import numpy as np

DEFAULT = (1.0, 1.0)   # pair sweep (D312): all 25 pairs w1|w2 (flow steps 0-4 | 5-9) over {0.25, 0.5, 0.75, 1, 2}
CANDIDATES = [(0.25, 0.25), (0.25, 0.5), (0.25, 0.75), (0.25, 1.0), (0.25, 2.0), (0.5, 0.25), (0.5, 0.5), (0.5, 0.75), (0.5, 1.0), (0.5, 2.0), (0.75, 0.25), (0.75, 0.5), (0.75, 0.75), (0.75, 1.0), (0.75, 2.0), (1.0, 0.25), (1.0, 0.5), (1.0, 0.75), (1.0, 2.0), (2.0, 0.25), (2.0, 0.5), (2.0, 0.75), (2.0, 1.0), (2.0, 2.0)] + [DEFAULT]
H16, H3 = 15, 29   # plan indices of 1.6 s and 3.0 s (0.1 s steps, index = round(t/0.1) - 1)
_RX = {
    "coc_stop": [r"\bstop", r"\bhalt", r"come to a stop"],
    "coc_slow": [r"slow", r"decelerat", r"brak", r"yield", r"keep distance", r"maintain (a )?(safe )?(distance|gap)"],
    "coc_accel": [r"accelerat", r"speed up", r"proceed", r"resume", r"go ahead", r"continue"],
    "coc_keep": [r"keep lane", r"maintain lane", r"stay in", r"continue straight", r"keep (the )?current"],
    "coc_nudge_l": [r"nudge (to the )?left", r"shift left", r"move (slightly )?left"],
    "coc_nudge_r": [r"nudge (to the )?right", r"shift right", r"move (slightly )?right"],
    "coc_lc_l": [r"lane change to the left", r"change lanes? (to the )?left", r"merge left"],
    "coc_lc_r": [r"lane change to the right", r"change lanes? (to the )?right", r"merge right"],
    "coc_turn_l": [r"turn left", r"left turn"],
    "coc_turn_r": [r"turn right", r"right turn"],
}


def pair_name(p) -> str:
    return f"{p[0]:g}|{p[1]:g}"


def coc_flags(coc_text: str) -> dict:
    t = (coc_text or "").lower()
    return {k: float(any(re.search(p, t) for p in pats)) for k, pats in _RX.items()}


def is_turn(nav_text: str, coc_text: str) -> bool:
    """Turn exemption: the gate keeps the default pair on turns (open-loop gains were negative there)."""
    f = coc_flags(coc_text); n = (nav_text or "").lower()
    return bool(f["coc_turn_l"] or f["coc_turn_r"] or ("turn left" in n) or ("turn right" in n))


def ego_speed_accel(history_xyz: np.ndarray) -> tuple[float, float]:
    """speed = last 0.1 s step; accel = (last step speed - first step speed) / 1.4 s (16 points at 0.1 s)."""
    h = np.asarray(history_xyz, dtype=float).reshape(-1, 3)
    d = np.hypot(np.diff(h[:, 0]), np.diff(h[:, 1])) / 0.1
    return float(d[-1]), float((d[-1] - d[0]) / (0.1 * (len(d) - 1)))


def _dis(vc, vp, pre):
    vc = np.asarray(vc, np.float32); vp = np.asarray(vp, np.float32); d = vc - vp
    return {f"{pre}d_acc_2s": float(d[:20, 0].mean()), f"{pre}d_cur_2s": float(d[:20, 1].mean()), f"{pre}d_acc_all": float(d[:, 0].mean()),
            f"{pre}d_cur_all": float(d[:, 1].mean()), f"{pre}d_acc_abs": float(np.abs(d[:, 0]).mean()), f"{pre}d_cur_abs": float(np.abs(d[:, 1]).mean()),
            f"{pre}vp_acc_2s": float(vp[:20, 0].mean()), f"{pre}vc_acc_2s": float(vc[:20, 0].mean())}


def features(history_xyz, nav_text, coc_text, ppl, v_coc0, v_prompt0, v_coc5, v_prompt5, plans) -> dict:
    """Ordered dict of named inputs (the order is the feature vector order)."""
    speed, accel = ego_speed_accel(history_xyz)
    n = (nav_text or "").lower()
    f = {"speed": speed, "accel": accel, "log_ppl": float(np.log(max(float(ppl), 1e-6))), "nav_left": float("left" in n), "nav_right": float("right" in n)}
    f.update(coc_flags(coc_text)); f.update(_dis(v_coc0, v_prompt0, "s0_")); f.update(_dis(v_coc5, v_prompt5, "s5_"))
    P0 = np.asarray(plans[DEFAULT], float)
    for p in CANDIDATES:
        if p == DEFAULT: continue
        P = np.asarray(plans[p], float); nm = pair_name(p)
        for k, h in ((H16, "1.6s"), (H3, "3s")):
            f[f"plan_{nm}_dlon_{h}"] = float(P[k, 0] - P0[k, 0]); f[f"plan_{nm}_dlat_{h}"] = float(P[k, 1] - P0[k, 1])
    f["plan_1|1_lon_3s"] = float(P0[H3, 0]); f["plan_1|1_lat_3s"] = float(P0[H3, 1])
    return f


def feature_vector(f: dict, names: list[str]) -> np.ndarray:
    return np.array([f[k] for k in names], dtype=np.float64)


def predict(model: dict, x: np.ndarray) -> float:
    """model = {names, mu, sd, w, b} (standardised ridge)."""
    z = (x - np.asarray(model["mu"])) / np.asarray(model["sd"]); return float(z @ np.asarray(model["w"]) + model["b"])


def choose(pred: float, plans, tau: float, turn: bool = False):
    """Return the chosen pair. Cancel the predicted lon error with a candidate's own lon offset at 3 s; default if unsure."""
    if turn or abs(pred) <= tau:
        return DEFAULT
    P0 = np.asarray(plans[DEFAULT], float)
    best, best_res = DEFAULT, abs(pred)
    for p in CANDIDATES:
        if p == DEFAULT: continue
        res = abs((np.asarray(plans[p], float)[H3, 0] - P0[H3, 0]) + pred)
        if res < best_res:
            best, best_res = p, res
    return best

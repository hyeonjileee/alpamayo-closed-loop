"""Value-function inputs (D312-D314), the same code offline (vf_train.py) and in the driver (entrypoint_vf.py). Pure numpy.

Per decision (every fresh plan, 1.6 s apart) the value function sees
  state     now: 49 gate features (speed / accel, CoC words, perplexity, nav, CoC-vs-prompt velocity fields; gate_features.features),
            ego kinematics from the 1.6 s history, the scene vector (VLM hidden at the prompt end and at the CoC end, PCA 32 + 32)
            and the rear-camera vector (ResNet18 of rear_left / rear_right, latest frame, 2 x 3 grid, PCA 32)
  history   the same scene / rear vectors, speed and chosen action at the previous 3 decisions of the drive (zeros + mask before
            the drive's 4th decision): what happened beside / behind earlier, which the VLM's 0.4 s of frames does not hold
  candidate the plan that would be sent (route guard applied, D314) at 0.4 / 1.0 / 1.6 / 2.0 / 3.2 s in the t0 rig frame, its offsets
            from the default plan (0.5|0.5, k 1), implied speeds, heading at 3.2 s, pair one-hot, k - 1, and (D318) its lateral offset from
            the received route at those points + the car's own offset now
and predicts the candidate's cost (expected scene-score loss, cand_outcomes.py) minus the default's.
"""
from __future__ import annotations
import numpy as np

GEO = (4, 10, 16, 20, 32)            # indices into [current pose] + 64 plan points = 0.4 / 1.0 / 1.6 / 2.0 / 3.2 s
NHIST = 3
# gate_features.features entries that do not depend on which candidates were sampled (the step-0 velocity fields are the same in every
# packed block: same start noise, t = 0); the step-5 fields and the plan offsets are left out (the candidate block covers the plans)
S0 = ("d_acc_2s", "d_cur_2s", "d_acc_all", "d_cur_all", "d_acc_abs", "d_cur_abs", "vp_acc_2s", "vc_acc_2s")


def gate_names(coc_flag_names) -> list:
    return ["speed", "accel", "log_ppl", "nav_left", "nav_right"] + list(coc_flag_names) + [f"s0_{x}" for x in S0]


def gate_state(GF, hist, nav_text: str, coc_text: str, ppl: float, v_coc0, v_prompt0) -> np.ndarray:
    """the driver's side of the label columns f_<name> (gate_features as in the labeler)"""
    speed, accel = GF.ego_speed_accel(hist); n = (nav_text or "").lower()
    f = {"speed": speed, "accel": accel, "log_ppl": float(np.log(max(float(ppl), 1e-6))), "nav_left": float("left" in n), "nav_right": float("right" in n)}
    f.update(GF.coc_flags(coc_text)); f.update(GF._dis(v_coc0, v_prompt0, "s0_"))
    return np.array([f[k] for k in gate_names(GF._RX.keys())], np.float64)


def kinematics(hist: np.ndarray) -> np.ndarray:
    """hist (16, 3) ego positions over the last 1.5 s (t0 rig frame) -> speed now, mean speed over 0.5 / 1.5 s, accel, jerk, yaw rate"""
    h = np.asarray(hist, np.float64)[:, :2]; v = np.linalg.norm(np.diff(h, axis=0), axis=1) / 0.1
    a = np.diff(v) / 0.1; hd = np.unwrap(np.arctan2(np.diff(h[:, 1]), np.diff(h[:, 0])))
    return np.array([v[-1], v[-5:].mean(), v.mean(), (v[-1] - v[-6]) / 0.5, (a[-1] - a[0]) / 1.3, (hd[-1] - hd[-4]) / 0.3, float(v[-1] < 0.5)])


def project(x: np.ndarray, mu: np.ndarray, comp: np.ndarray) -> np.ndarray:
    return (np.asarray(x, np.float64) - mu) @ comp.T


def rear_raw(grid: np.ndarray) -> np.ndarray:
    """grid (2 cams, >= 1 frames, 6 x 512): ResNet18 layer4 averaged on a 2 x 3 grid per image, frame 0 = the latest (rear_embed.py
    'grid'). D314 probe (RESULT_rear_probe.md): keeping where in the image the car is sees the follower far better than the global
    average (closing follower AUC 0.63 -> 0.73, rear gap R^2 0.27 -> 0.44), so the latest frame's grid of both cameras is used"""
    g = np.asarray(grid, np.float64)
    return np.concatenate([g[0, 0], g[1, 0]])


def state_vector(gate: np.ndarray, hist: np.ndarray, hid_prompt: np.ndarray, hid_coc: np.ndarray, rear_glob: np.ndarray, P: dict) -> tuple[np.ndarray, np.ndarray]:
    """-> (full state vector, compact vector kept for the next decisions' history)"""
    sp = project(hid_prompt, P["scene_p_mu"], P["scene_p"]); sc = project(hid_coc, P["scene_c_mu"], P["scene_c"])
    rr = project(rear_raw(rear_glob), P["rear_mu"], P["rear"]); kin = kinematics(hist)
    compact = np.concatenate([sp, sc, rr, kin[:1]])
    return np.concatenate([np.asarray(gate, np.float64), kin, sp, sc, rr]), compact


def history_vector(prev: list, n_compact: int, n_action: int) -> np.ndarray:
    """prev: up to NHIST (compact vector, action vector) of the previous decisions, most recent first -> fixed length, with a mask"""
    out = []
    for i in range(NHIST):
        if i < len(prev):
            c, act = prev[i]; out += [np.asarray(c, np.float64), np.asarray(act, np.float64), [1.0]]
        else:
            out += [np.zeros(n_compact), np.zeros(n_action), [0.0]]
    return np.concatenate(out)


def action_vector(pair_index: int, k: float, npairs: int) -> np.ndarray:
    return np.concatenate([np.eye(npairs)[pair_index], [k - 1.0]])


NROUTE = 12


def route_features(route, xy_geo, ego_xy) -> np.ndarray:
    """D318: where the (guarded) candidate is against the received route (route guard's Polyline, the merged route messages; ~ the human
    path, median 0.33 m): signed lateral offset (+ left, clipped to 6 m) at the GEO points and whether the route covers them, plus the
    car's own offset now and its coverage - what the lateral-exit risk depends on (41 % of the open-loop oracle gain, D317)"""
    out = np.zeros(NROUTE)
    if route is None:
        return out
    for i, q in enumerate(np.asarray(xy_geo, np.float64)):
        st, lat, _ = route.project(q); cov = route.covers(st)
        out[i], out[5 + i] = (float(np.clip(lat, -6, 6)) if cov else 0.0), float(cov)
    st0, e, _ = route.project(np.asarray(ego_xy, np.float64)); c0 = route.covers(st0)
    out[10], out[11] = (float(np.clip(e, -6, 6)) if c0 else 0.0), float(c0)
    return out


def cand_vector(g: np.ndarray, g_default: np.ndarray, speed: float, pair_index: int, k: float, npairs: int, route_f=None) -> np.ndarray:
    """g, g_default (5, 2): guarded plan points at GEO (t0 rig frame) for this candidate and the default (0.5|0.5, k 1); route_f:
    route_features of this candidate (zeros = no route)"""
    g = np.asarray(g, np.float64); d = g - np.asarray(g_default, np.float64); t = np.array(GEO) * 0.1
    sp = np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], g]), axis=0), axis=1) / np.diff(np.r_[0.0, t])
    hd = np.arctan2(g[-1, 1] - g[-2, 1], g[-1, 0] - g[-2, 0])
    base = [g.ravel(), d.ravel(), sp - speed, [hd], action_vector(pair_index, k, npairs)]
    # route entries only when given: a model trained without them must not see always-zero inputs (its standardisation would blow
    # up real values at deploy); the driver drops them for such models (entrypoint_vf.py, nfeat)
    return np.concatenate(base + ([np.asarray(route_f, np.float64)] if route_f is not None else []))

"""A3 (D376): per-time traffic layout around an ego pose from logged tracks (rollout_slim arrays), vectorised over times.
Same strip geometry as the current head labels (frames_dataset.truth: straight along the ego heading, own lane |dy| < 1.8 m), plus the
next lanes (1.8 <= |dy| < 7 m, the 10-25 case was 3-6 m) ahead and behind, and the hard-case flags used to oversample training rows and
to pick the A2 render windows."""
import numpy as np

LANE, ADJ = 1.8, 7.0
MOVE, STAND, STOP = 1.0, 0.5, 2.0          # m/s: a lead 'moving' / 'standing'; the ego 'stopped'


def yaw_of(q):
    q = np.asarray(q, float)
    return np.arctan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))   # x y z w


def ego_at(z, ts, which="ego"):
    """(center xy of the ego box, heading unit vector, yaw, speed) at times ts from the slim's ego_* or gt_* rig track"""
    et = z[f"{which}_t"].astype(np.int64); ex = z[f"{which}_xyz"][:, :2].astype(float); yw = np.unwrap(yaw_of(z[f"{which}_quat"]))
    x = np.interp(ts, et, ex[:, 0]); y = np.interp(ts, et, ex[:, 1]); a = np.interp(ts, et, yw)
    h = np.stack([np.cos(a), np.sin(a)], 1)
    off = z["rig_to_aabb"][:2].astype(float) if len(z["rig_to_aabb"]) else np.zeros(2)
    c = np.stack([x, y], 1) + np.stack([h[:, 0] * off[0] - h[:, 1] * off[1], h[:, 1] * off[0] + h[:, 0] * off[1]], 1)
    t0 = np.maximum(ts - 200_000, et[0]); t1 = np.maximum(np.minimum(ts + 200_000, et[-1]), t0 + 1)   # window kept inside the track
    v = np.hypot(np.interp(t1, et, ex[:, 0]) - np.interp(t0, et, ex[:, 0]), np.interp(t1, et, ex[:, 1]) - np.interp(t0, et, ex[:, 1])) / ((t1 - t0) / 1e6)
    return c, h, a, v


def layout(z, ts, c, h, a, v):
    """per time: nearest actor per zone (own / left / right x ahead / behind): gap (m, box to box along the heading), dy, speed,
    closing speed (positive = getting closer), relative yaw (deg); NaN when the zone is empty"""
    ts = np.asarray(ts, np.int64); n = len(ts); hl = float(z["ego_aabb"][0]) / 2
    nrm = np.stack([-h[:, 1], h[:, 0]], 1); vel = v[:, None] * h
    zones = {k: {f: np.full(n, np.nan) for f in ("gap", "dy", "spd", "close", "ryaw")} for k in
             ("own_f", "left_f", "right_f", "own_r", "left_r", "right_r")}
    for j in range(len(z["act_ids"])):
        k = z["act_idx"] == j; at = z["act_t"][k].astype(np.int64)
        if len(at) < 2:
            continue
        o = np.argsort(at); at = at[o]; ax = z["act_xyz"][k][o][:, :2].astype(float); ay = np.unwrap(z["act_yaw"][k][o].astype(float))
        live = (ts >= at[0]) & (ts <= at[-1])
        if not live.any():
            continue
        q = np.stack([np.interp(ts, at, ax[:, 0]), np.interp(ts, at, ax[:, 1])], 1); d = q - c
        dx = (d * h).sum(1); dy = (d * nrm).sum(1)
        dt = 100_000; va = np.stack([np.interp(ts + dt, at, ax[:, 0]) - np.interp(ts - dt, at, ax[:, 0]),
                                     np.interp(ts + dt, at, ax[:, 1]) - np.interp(ts - dt, at, ax[:, 1])], 1) / (2 * dt / 1e6)
        spd = np.hypot(va[:, 0], va[:, 1]); rel = ((va - vel) * h).sum(1)
        ryaw = np.degrees(np.angle(np.exp(1j * (np.interp(ts, at, ay) - a))))
        gap = np.abs(dx) - hl - float(z["act_dims"][j][0]) / 2
        for side, m_lat in (("own", np.abs(dy) < LANE), ("left", (dy >= LANE) & (dy < ADJ)), ("right", (dy <= -LANE) & (dy > -ADJ))):
            for fr, m_lon, cl in (("f", dx > 0, -rel), ("r", dx < 0, rel)):
                zk = zones[f"{side}_{fr}"]; m = live & m_lat & m_lon & ~(gap >= np.nan_to_num(zk["gap"], nan=np.inf))
                for f, val in (("gap", gap), ("dy", dy), ("spd", spd), ("close", cl), ("ryaw", ryaw)):
                    zk[f][m] = val[m]
    return zones


def flags(Z, v):
    """hard-case and positive flags per time (booleans) from layout() zones and the ego speed"""
    g = lambda k, f: Z[k][f]
    stopped = v < STOP
    own_lead = g("own_f", "gap") < 40; own_mv = own_lead & (g("own_f", "spd") > MOVE); own_st = own_lead & (g("own_f", "spd") < STAND)
    adj_mv = np.zeros(len(v), bool); adj_turn = np.zeros(len(v), bool)
    for s in ("left_f", "right_f"):
        m = (g(s, "gap") < 40) & (g(s, "spd") > MOVE); adj_mv |= m; adj_turn |= m & (np.abs(g(s, "ryaw")) > 20)
    rear_own_ttc = (g("own_r", "gap") < 40) & (g("own_r", "close") > 0.5) & (g("own_r", "gap") / np.maximum(g("own_r", "close"), 0.1) < 4)
    rear_adj = np.zeros(len(v), bool)
    for s in ("left_r", "right_r"):
        rear_adj |= (g(s, "gap") < 30) & (g(s, "close") > 1.0)
    own_r_quiet = ~((g("own_r", "gap") < 40) & (g("own_r", "close") > 0.5) & (g("own_r", "gap") / np.maximum(g("own_r", "close"), 0.1) < 6))
    front_adj_close = np.zeros(len(v), bool)
    for s in ("left_f", "right_f"):
        front_adj_close |= g(s, "gap") < 15
    return {
        "pos_depart": stopped & own_mv,                                   # the lead in our lane starts (v2 departure label)
        "hn_adj_move_own_stand": stopped & own_st & adj_mv,               # the 10-25 mistake: next lane goes, our lead stands
        "hn_adj_move_own_empty": stopped & ~own_lead & adj_mv,            # next lane goes, nothing in our lane
        "hn_adj_turn": stopped & ~own_mv & adj_turn,                      # next-lane car turning (|rel yaw| > 20 deg), our lane not moving
        "pos_rear_ttc": ~stopped & rear_own_ttc,                          # follower in our lane, TTC < 4 s
        "hn_rear_adj": ~stopped & rear_adj & own_r_quiet,                 # next-lane car closing from behind, our lane quiet
        "hn_front_adj_close": front_adj_close & ~(g("own_f", "gap") < 30),  # next-lane car close ahead, our lane free
    }

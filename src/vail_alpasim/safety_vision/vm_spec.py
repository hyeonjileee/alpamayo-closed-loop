"""Vision module v1 (D380) — the one place that defines inputs and outputs (index, training, evaluation and the runtime all import it).
Frame: x forward along our lane, lateral l left +, metres / m/s / rad as noted. Ego reference point = centre of the ego box.
Slots: F<k> / R<k> = nearest vehicle in front of / behind us in lane k (0 ours, +1 left next lane, -1 right next lane, +-2 the next
ones), lanes followed along our lane centre line (not a straight strip). gap = bumper to bumper along the lane (negative = alongside).
Every regression is a Laplace distribution (mean, scale b): the guard can use mean +- k*b; presence and flags are probabilities."""
import numpy as np

CAMS = ["camera_front_wide_120fov", "camera_front_tele_30fov", "camera_cross_left_120fov", "camera_cross_right_120fov",
        "camera_rear_left_70fov", "camera_rear_right_70fov"]
AGES = [0.0, 0.4, 0.8, 1.6, 2.4]            # seconds before the newest frame
W = 4                                         # end times per training clip (0.4 s apart)
H, WD = 224, 392                              # encoder input (as the deployed heads: 512x288 JPEG -> 392x224 bilinear)
HI_CAMS = ["camera_front_wide_120fov", "camera_front_tele_30fov"]   # G (10-26 21:1x, --hires): these two at the stored 512x288, no final resize
HI_H, HI_W = 288, 512


def cam_hw(cam, hires=False):
    return (HI_H, HI_W) if hires and cam in HI_CAMS else (H, WD)


def n_cells(cam, hires=False):
    h, w = cam_hw(cam, hires); return (h // 16) * (w // 16)
SLOTS = [f"{d}{k}" for k in (0, 1, -1, 2, -2) for d in ("F", "R")]
# per slot: (field, kind, scale)  kind: bce = probability, lap = Laplace regression in units of `scale`
SLOT_FIELDS = [("pres", "bce", 1), ("gap", "lap", 10.0), ("l", "lap", 1.0), ("spd", "lap", 5.0), ("vl", "lap", 1.0), ("close", "lap", 3.0),
               ("acc", "lap", 2.0), ("onc", "bce", 1), ("ds16", "lap", 10.0), ("ds32", "lap", 20.0), ("big", "bce", 1)]
VRU_FIELDS = [("vru_pres", "bce", 1), ("vru_gap", "lap", 10.0), ("vru_l", "lap", 1.0), ("vru_spd", "lap", 2.0)]
EGO_FIELDS = [("map_ok", "bce", 1), ("ego_l", "lap", 0.5), ("ego_psi", "lap", 0.05), ("lane_w", "lap", 0.5), ("d_road_left", "lap", 3.0),
              ("d_road_right", "lap", 3.0), ("adj_left", "bce", 1), ("adj_right", "bce", 1), ("onc_left", "bce", 1)]
STOP_FIELDS = [("stop_pres", "bce", 1), ("stop_dist", "lap", 20.0)]
GROUPS = [(s, [(f"{s}_{f}", k, sc) for f, k, sc in SLOT_FIELDS]) for s in SLOTS] + [("vru", VRU_FIELDS), ("ego", EGO_FIELDS), ("stop", STOP_FIELDS)]
TARGETS = [t for _, fs in GROUPS for t in fs]
NAMES = [t[0] for t in TARGETS]
# loss weight multipliers (the guard's most used quantities)
LW = {**{f"{s}_{f}": 2.0 for s in ("F0", "R0") for f in ("gap", "close", "spd", "pres")}, **{f"{s}_pres": 1.5 for s in ("F1", "R1", "F-1", "R-1")}}
LW_EGO = {"ego_l": 3.0, "ego_psi": 3.0}      # E (19:2x): the ego-in-lane outputs, which B never learned (corr 0.03)


def n_out(fields):
    return sum(1 if k == "bce" else 2 for _, k, _ in fields)


def targets(E):
    """label frame (lane_labels columns) -> (n, len(TARGETS)) float array, NaN = no label"""
    Y = np.full((len(E), len(TARGETS)), np.nan, np.float32); mo = E.map_ok.to_numpy() == 1
    lo = (E.lane_ok.to_numpy() == 1) if "lane_ok" in E else mo          # v2 labels: no ego-in-lane targets where the map is off
    for j, (name, kind, sc) in enumerate(TARGETS):
        if name.endswith("_onc") and name[:-4] in SLOTS:
            s = name[:-4]; p = E[f"{s}_pres"].to_numpy() == 1
            v = np.where(p, (np.abs(E[f"{s}_ryaw"].to_numpy()) > 90).astype(float), np.nan)
        elif name in E:
            v = E[name].to_numpy().astype(float)
        else:
            v = np.full(len(E), np.nan)
        if name in ("ego_l", "ego_psi", "lane_w", "d_road_left", "d_road_right"):
            v = np.where(lo, v, np.nan)
        if name == "stop_pres":
            v = np.where(mo, v, np.nan)
        if name.endswith("_pres") and name[:-5] in SLOTS:
            v = np.nan_to_num(v, nan=0.0)
        if name in ("d_road_left", "d_road_right"):
            v = np.minimum(v, 15.0)
        if name == "stop_dist":
            v = np.where(mo, v, np.nan)
        Y[:, j] = v
    return Y, NAMES


def split_out(out, fields):
    """raw head output (..., n_out) -> {name: (mean or logit, log_b or None)}"""
    d, i = {}, 0
    for name, kind, sc in fields:
        if kind == "bce":
            d[name] = (out[..., i], None); i += 1
        else:
            d[name] = (out[..., i], out[..., i + 1]); i += 2
    return d


def apply_calib(P, calib):
    """raw outputs (..., n_targets, 2) -> calibrated copy: probability logits / T, Laplace log-scales + log(b_factor) (vm_calib.py)"""
    if not calib:
        return P
    P = P.copy()
    for j, (name, kind, sc) in enumerate(TARGETS[:P.shape[-2]]):
        if kind == "bce" and name in calib.get("temp", {}):
            P[..., j, 0] = P[..., j, 0] / calib["temp"][name]
        elif kind == "lap" and name in calib.get("b_factor", {}):
            P[..., j, 1] = P[..., j, 1] + np.log(calib["b_factor"][name])
    return P


# lane lines (10-27, --lane checkpoints): painted lines as an offline lane teacher sees them in front_wide (CLRerNet, checked by UFLDv2;
# perc/lanet/lane_fields.py), image based, not the HD map. Rig frame at the ego box centre (x forward, y left +): y0 = a line's lateral
# offset at the box, y10 / y20 = 10 / 20 m ahead. L / R = the lines left / right of the ego, LL / RR = the next ones out. ok = the teacher
# sees that line. ln_ego_l / ln_psi / ln_w = ego offset from the painted-lane centre (left +), heading error, lane width (only where both
# lines are seen 2.4-4.8 m apart).
LANE_FIELDS = [("ln_L_ok", "bce", 1), ("ln_L_y0", "lap", 0.5), ("ln_L_y10", "lap", 1.0), ("ln_L_y20", "lap", 1.0),
               ("ln_R_ok", "bce", 1), ("ln_R_y0", "lap", 0.5), ("ln_R_y10", "lap", 1.0), ("ln_R_y20", "lap", 1.0),
               ("ln_LL_ok", "bce", 1), ("ln_LL_y0", "lap", 1.0), ("ln_RR_ok", "bce", 1), ("ln_RR_y0", "lap", 1.0),
               ("ln_ego_l", "lap", 0.5), ("ln_psi", "lap", 0.05), ("ln_w", "lap", 0.5)]
LW_LANE = {"ln_L_y0": 2.0, "ln_R_y0": 2.0, "ln_ego_l": 2.0, "ln_L_ok": 1.5, "ln_R_ok": 1.5}


def enable_lane():
    """switch the module lists to a lane checkpoint's outputs (appended after the v1 ones, so every v1 column keeps its index)"""
    if all(g != "lane" for g, _ in GROUPS):
        GROUPS.append(("lane", LANE_FIELDS)); TARGETS.extend(LANE_FIELDS); NAMES.extend(n for n, _, _ in LANE_FIELDS)


def match(n_targets):
    """call with a prediction file's column count: turns the lane (and painted-lane lead) outputs on for those checkpoints"""
    if n_targets > len(TARGETS):
        enable_lane()
    if n_targets > len(TARGETS):
        enable_pl()
    if n_targets > len(TARGETS):
        enable_x()
    assert n_targets <= len(TARGETS), (n_targets, len(TARGETS))


# temporal arms (10-27, T1 / T2): ego rig pose at t - o in the rig frame at t (dx, dy, dyaw) for these offsets (s); vm_egomo.py
EGO_OFFS = [0.4, 0.8, 1.2, 1.6, 2.4]


# painted-lane lead (10-27 D387, --pl-sep checkpoints): from the lane teacher's lines + the logged tracks (perc/lanet/pl_labels.py).
# pl_F = the nearest vehicle whose centre is between MY painted lines, 0-20 m ahead (pres / gap / offset from the painted-lane centre);
# pl_F0_in = the map-lane lead F0 (gap <= 20 m) is between my painted lines. Appended after the lane outputs.
PL_FIELDS = [("pl_F_pres", "bce", 1), ("pl_F_gap", "lap", 10.0), ("pl_F_l", "lap", 1.0), ("pl_F0_in", "bce", 1)]


def enable_pl():
    enable_lane()
    if all(g != "pl" for g, _ in GROUPS):
        GROUPS.append(("pl", PL_FIELDS)); TARGETS.extend(PL_FIELDS); NAMES.extend(n for n, _, _ in PL_FIELDS)


# v1.5 x query (10-28, vm_v15 --x-sep checkpoints; labels vm_v15/x_labels.py, index vm5): road-edge distance with the fixed label
# (only edges within 30 deg of our heading and 2.5 m of our height), a crossing car ahead (0-40 m, 50-130 deg, toward our path), the
# F0 / R0 closing speed again with closing rows weighted, and a direct TTC < 2 s probability for F0 / R0. Appended after the pl outputs;
# own query + 2-layer decoder on the v1.4 memory, every v1.4 output unchanged.
X_FIELDS = [("x_road_left", "lap", 3.0), ("x_road_right", "lap", 3.0), ("x_cross_pres", "bce", 1), ("x_cross_gap", "lap", 10.0),
            ("x_F0_close", "lap", 3.0), ("x_R0_close", "lap", 3.0), ("x_F0_ttc2", "bce", 1), ("x_R0_ttc2", "bce", 1)]
LW_X = {"x_road_left": 2.0, "x_road_right": 2.0, "x_cross_pres": 2.0, "x_F0_ttc2": 2.0, "x_R0_ttc2": 2.0, "x_F0_close": 1.5, "x_R0_close": 1.5}
X_CLOSE_W = 4.0        # extra row weight on x_*_close where the true closing speed > 0.5 m/s (weight 1 + X_CLOSE_W)


def enable_x():
    enable_pl()
    if all(g != "x" for g, _ in GROUPS):
        GROUPS.append(("x", X_FIELDS)); TARGETS.extend(X_FIELDS); NAMES.extend(n for n, _, _ in X_FIELDS)

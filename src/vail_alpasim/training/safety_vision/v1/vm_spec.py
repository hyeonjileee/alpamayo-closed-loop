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
    for j, (name, kind, sc) in enumerate(TARGETS):
        if kind == "bce" and name in calib.get("temp", {}):
            P[..., j, 0] = P[..., j, 0] / calib["temp"][name]
        elif kind == "lap" and name in calib.get("b_factor", {}):
            P[..., j, 1] = P[..., j, 1] + np.log(calib["b_factor"][name])
    return P
